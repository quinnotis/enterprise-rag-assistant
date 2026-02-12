"""
RAG (Retrieval-Augmented Generation) Pipeline.
Combines retrieval with LLM generation for citation-style answers.
"""

import time
from typing import Optional

from pydantic import BaseModel, Field

from .vector_store import VectorStore, SearchResult
from ..core.config import get_settings
from ..core.auth import User, RoleManager, DocumentAccessFilter
from ..core.logging import get_audit_logger


class Citation(BaseModel):
    """Represents a citation from source documents."""

    source: str = Field(..., description="Document source path")
    content: str = Field(..., description="Cited content snippet")
    relevance_score: float = Field(..., description="Relevance score")
    chunk_id: str = Field(..., description="Chunk identifier")


class RetrievalResult(BaseModel):
    """Result from the retrieval step."""

    query: str = Field(..., description="Original query")
    retrieved_chunks: list[dict] = Field(default_factory=list)
    retrieval_time_ms: float = Field(..., description="Time to retrieve")

    @property
    def context(self) -> str:
        """Concatenated context from retrieved chunks."""
        return "\n\n---\n\n".join(
            chunk["content"] for chunk in self.retrieved_chunks
        )


class RAGResponse(BaseModel):
    """Complete RAG response with answer and citations."""

    query: str = Field(..., description="Original query")
    answer: str = Field(..., description="Generated answer")
    citations: list[Citation] = Field(default_factory=list)
    retrieval_time_ms: float = Field(...)
    generation_time_ms: float = Field(...)
    total_time_ms: float = Field(...)
    model_used: str = Field(..., description="LLM model used")
    chunks_retrieved: int = Field(..., description="Number of chunks retrieved")


class RAGPipeline:
    """
    Complete RAG pipeline with retrieval and generation.

    Features:
    - Configurable retrieval parameters
    - Role-based document filtering
    - Citation-style responses
    - Audit logging
    - LLM abstraction (OpenAI/Bedrock)

    Example:
        pipeline = RAGPipeline(vector_store=store)
        response = pipeline.query(
            query="What is the company's vacation policy?",
            user=current_user,
        )
    """

    def __init__(
        self,
        vector_store: VectorStore,
        role_manager: Optional[RoleManager] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ):
        self.settings = get_settings()
        self.vector_store = vector_store
        self.role_manager = role_manager or RoleManager()
        self.access_filter = DocumentAccessFilter(self.role_manager)
        self.audit_logger = get_audit_logger()

        self.top_k = top_k or self.settings.retrieval_top_k
        self.similarity_threshold = (
            similarity_threshold or self.settings.similarity_threshold
        )

        self._llm = self._initialize_llm()

    def _initialize_llm(self):
        """Initialize LLM based on configuration."""
        from ..core.config import LLMProvider

        if self.settings.llm_provider == LLMProvider.OPENAI:
            return self._create_openai_llm()
        elif self.settings.llm_provider == LLMProvider.ANTHROPIC:
            return self._create_anthropic_llm()
        elif self.settings.llm_provider == LLMProvider.BEDROCK:
            return self._create_bedrock_llm()
        else:
            raise ValueError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    def _create_openai_llm(self):
        """Create OpenAI LLM client."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required: pip install openai")

        return OpenAI(api_key=self.settings.openai_api_key)

    def _create_anthropic_llm(self):
        """Create Anthropic LLM client."""
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic package required: pip install anthropic")

        return anthropic.Anthropic(api_key=self.settings.anthropic_api_key)

    def _create_bedrock_llm(self):
        """Create Bedrock LLM client."""
        try:
            import boto3
        except ImportError:
            raise ImportError("boto3 package required: pip install boto3")

        return boto3.client(
            "bedrock-runtime",
            region_name=self.settings.aws_region,
        )

    def retrieve(
        self,
        query: str,
        user: Optional[User] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant documents for a query.

        Args:
            query: User's question
            user: User making the request (for access control)

        Returns:
            RetrievalResult with retrieved chunks
        """
        start_time = time.time()

        # Build filter for role-based access
        filter_dict = None
        if user and self.settings.enable_rbac:
            filter_dict = self.access_filter.get_retrieval_filter(user.id)

        # Search vector store
        results = self.vector_store.search(
            query=query,
            k=self.top_k,
            filter=filter_dict,
        )

        # Filter by similarity threshold
        filtered_results = [
            r for r in results if r.score >= self.similarity_threshold
        ]

        retrieval_time = (time.time() - start_time) * 1000

        return RetrievalResult(
            query=query,
            retrieved_chunks=[r.to_dict() for r in filtered_results],
            retrieval_time_ms=retrieval_time,
        )

    def generate(
        self,
        query: str,
        context: str,
        citations: list[SearchResult],
    ) -> tuple[str, float]:
        """
        Generate answer using LLM.

        Returns:
            Tuple of (answer, generation_time_ms)
        """
        start_time = time.time()

        # Build prompt with context
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query, context, citations)

        # Generate response
        from ..core.config import LLMProvider

        if self.settings.llm_provider == LLMProvider.OPENAI:
            answer = self._generate_openai(system_prompt, user_prompt)
        elif self.settings.llm_provider == LLMProvider.ANTHROPIC:
            answer = self._generate_anthropic(system_prompt, user_prompt)
        else:
            answer = self._generate_bedrock(system_prompt, user_prompt)

        generation_time = (time.time() - start_time) * 1000
        return answer, generation_time

    def _build_system_prompt(self) -> str:
        """Build system prompt for RAG."""
        return """You are an enterprise knowledge assistant. Your role is to:
1. Answer questions based ONLY on the provided context
2. Cite your sources using [Source: filename] format
3. If the context doesn't contain enough information, say so
4. Be concise and professional
5. Never make up information not in the context

When citing sources:
- Always include the source document name
- Quote relevant passages when appropriate
- If multiple sources support a point, cite all of them"""

    def _build_user_prompt(
        self,
        query: str,
        context: str,
        citations: list[SearchResult],
    ) -> str:
        """Build user prompt with context and citations."""
        # Build citation reference
        citation_list = "\n".join(
            f"[{i+1}] {c.metadata.get('source', 'Unknown')} "
            f"(relevance: {c.score:.2f})"
            for i, c in enumerate(citations)
        )

        return f"""Context Documents:
{context}

Available Sources:
{citation_list}

Question: {query}

Please answer the question based on the context above. Cite your sources."""

    def _generate_openai(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using OpenAI."""
        response = self._llm.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        return response.choices[0].message.content

    def _generate_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using Anthropic API."""
        response = self._llm.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=self.settings.llm_max_tokens,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.settings.llm_temperature,
        )
        return response.content[0].text

    def _generate_bedrock(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using AWS Bedrock."""
        import json

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self.settings.llm_max_tokens,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt}
            ],
            "temperature": self.settings.llm_temperature,
        })

        response = self._llm.invoke_model(
            modelId=self.settings.bedrock_model_id,
            contentType="application/json",
            accept="application/json",
            body=body,
        )

        result = json.loads(response["body"].read())
        return result["content"][0]["text"]

    def query(
        self,
        query: str,
        user: Optional[User] = None,
        session_id: Optional[str] = None,
    ) -> RAGResponse:
        """
        Execute complete RAG pipeline.

        Args:
            query: User's question
            user: User making the request
            session_id: Session identifier for audit logging

        Returns:
            RAGResponse with answer and citations
        """
        total_start = time.time()

        # Step 1: Retrieve relevant documents
        retrieval_result = self.retrieve(query, user)

        if not retrieval_result.retrieved_chunks:
            return RAGResponse(
                query=query,
                answer="I couldn't find any relevant information in the knowledge base to answer your question.",
                citations=[],
                retrieval_time_ms=retrieval_result.retrieval_time_ms,
                generation_time_ms=0,
                total_time_ms=(time.time() - total_start) * 1000,
                model_used=self.settings.llm_model,
                chunks_retrieved=0,
            )

        # Convert to SearchResult objects for generation
        search_results = [
            SearchResult(
                content=chunk["content"],
                metadata=chunk["metadata"],
                score=chunk["score"],
                id=chunk["id"],
            )
            for chunk in retrieval_result.retrieved_chunks
        ]

        # Step 2: Generate response
        answer, generation_time = self.generate(
            query=query,
            context=retrieval_result.context,
            citations=search_results,
        )

        # Build citations
        citations = [
            Citation(
                source=r.metadata.get("source", "Unknown"),
                content=r.content[:200] + "..." if len(r.content) > 200 else r.content,
                relevance_score=r.score,
                chunk_id=r.id,
            )
            for r in search_results
        ]

        total_time = (time.time() - total_start) * 1000

        # Audit log
        if user:
            self.audit_logger.log_query(
                user_id=user.id,
                user_role=user.role.value,
                prompt=query,
                response=answer,
                sources=[c.source for c in citations],
                latency_ms=total_time,
                session_id=session_id,
                documents_retrieved=len(citations),
                retrieval_scores=[c.relevance_score for c in citations],
                retrieval_latency_ms=retrieval_result.retrieval_time_ms,
                llm_latency_ms=generation_time,
            )

        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations,
            retrieval_time_ms=retrieval_result.retrieval_time_ms,
            generation_time_ms=generation_time,
            total_time_ms=total_time,
            model_used=self.settings.llm_model,
            chunks_retrieved=len(citations),
        )
