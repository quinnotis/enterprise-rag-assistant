"""
Response Agent - Formats and generates the final response.

Responsibilities:
- Response generation with LLM
- Citation formatting
- Answer structuring
- Confidence communication
"""

from typing import Optional
import json

from .base import BaseAgent, AgentResult, AgentContext, AgentStatus, AgentDecision
from ..core.config import get_settings, LLMProvider


class ResponseAgent(BaseAgent):
    """
    Generates well-formatted responses with proper citations.

    Features:
    - LLM-based response generation
    - Citation-style formatting
    - Confidence-aware language
    - Structured output
    """

    def __init__(
        self,
        llm_client=None,
        include_confidence: bool = True,
        max_response_length: int = 1000,
    ):
        super().__init__()
        self.llm_client = llm_client
        self.include_confidence = include_confidence
        self.max_response_length = max_response_length
        self.settings = get_settings()

        if not self.llm_client:
            self._initialize_llm()

    def _initialize_llm(self):
        """Initialize LLM client based on settings."""
        if self.settings.llm_provider == LLMProvider.OPENAI:
            try:
                from openai import OpenAI
                self.llm_client = OpenAI(api_key=self.settings.openai_api_key)
            except ImportError:
                raise ImportError("openai package required: pip install openai")
        elif self.settings.llm_provider == LLMProvider.ANTHROPIC:
            try:
                import anthropic
                self.llm_client = anthropic.Anthropic(
                    api_key=self.settings.anthropic_api_key
                )
            except ImportError:
                raise ImportError("anthropic package required: pip install anthropic")
        elif self.settings.llm_provider == LLMProvider.BEDROCK:
            try:
                import boto3
                self.llm_client = boto3.client(
                    "bedrock-runtime",
                    region_name=self.settings.aws_region,
                )
            except ImportError:
                raise ImportError("boto3 package required: pip install boto3")

    def should_run(self, context: AgentContext) -> bool:
        """Only run if we have validated documents."""
        return len(context.validated_documents) > 0

    async def execute(self, context: AgentContext) -> AgentResult:
        """
        Generate formatted response with citations.
        """
        decisions = []

        # Step 1: Build context from validated documents
        doc_context = self._build_context(context.validated_documents)
        decisions.append(AgentDecision(
            decision=f"Built context from {len(context.validated_documents)} documents",
            reasoning="Combining validated documents for response generation",
        ))

        # Step 2: Determine response style
        response_style = self._determine_style(context)
        decisions.append(AgentDecision(
            decision=f"Using {response_style} response style",
            reasoning="Based on query type and validation results",
        ))

        # Step 3: Generate response
        try:
            response = await self._generate_response(
                context.query,
                doc_context,
                context.validation_results,
                response_style,
            )
        except Exception as e:
            return AgentResult(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                error_message=f"LLM generation failed: {str(e)}",
                reasoning="Could not generate response due to LLM error",
            )

        # Step 4: Format citations
        citations = self._format_citations(context.validated_documents)

        # Step 5: Add confidence indicators if enabled
        if self.include_confidence:
            response = self._add_confidence_indicator(
                response, context.validation_results
            )

        # Update context
        context.final_response = response
        context.citations = citations

        # Calculate confidence
        confidence = self._calculate_confidence(context.validation_results)

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.SUCCESS,
            output={
                "response": response,
                "citations": citations,
                "response_style": response_style,
                "word_count": len(response.split()),
            },
            reasoning=f"Generated {response_style} response with {len(citations)} citations",
            confidence=confidence,
            metadata={
                "decisions": [d.model_dump() for d in decisions],
            },
        )

    def _build_context(self, documents: list[dict]) -> str:
        """Build context string from documents."""
        context_parts = []

        for i, doc in enumerate(documents, 1):
            source = doc.get("metadata", {}).get("source", "Unknown")
            content = doc.get("content", "")

            # Truncate very long content
            if len(content) > 1500:
                content = content[:1500] + "..."

            context_parts.append(
                f"[Document {i}] Source: {source}\n{content}"
            )

        return "\n\n---\n\n".join(context_parts)

    def _determine_style(self, context: AgentContext) -> str:
        """Determine appropriate response style."""
        query_lower = context.query.lower()

        # Check for specific patterns
        if any(w in query_lower for w in ["list", "enumerate", "all"]):
            return "list"
        elif any(w in query_lower for w in ["compare", "difference", "versus"]):
            return "comparison"
        elif any(w in query_lower for w in ["how to", "steps", "process"]):
            return "procedural"
        elif any(w in query_lower for w in ["explain", "what is", "define"]):
            return "explanatory"
        else:
            return "standard"

    async def _generate_response(
        self,
        query: str,
        context: str,
        validation_results: dict,
        style: str,
    ) -> str:
        """Generate response using LLM."""
        system_prompt = self._build_system_prompt(style)
        user_prompt = self._build_user_prompt(query, context, validation_results)

        if self.settings.llm_provider == LLMProvider.OPENAI:
            response = self.llm_client.chat.completions.create(
                model=self.settings.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            return response.choices[0].message.content
        elif self.settings.llm_provider == LLMProvider.ANTHROPIC:
            response = self.llm_client.messages.create(
                model=self.settings.anthropic_model,
                max_tokens=self.settings.llm_max_tokens,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.settings.llm_temperature,
            )
            return response.content[0].text
        else:
            # Bedrock
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.settings.llm_max_tokens,
                "system": system_prompt,
                "messages": [
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": self.settings.llm_temperature,
            })

            response = self.llm_client.invoke_model(
                modelId=self.settings.bedrock_model_id,
                contentType="application/json",
                accept="application/json",
                body=body,
            )

            result = json.loads(response["body"].read())
            return result["content"][0]["text"]

    def _build_system_prompt(self, style: str) -> str:
        """Build system prompt based on response style."""
        base_prompt = """You are an enterprise knowledge assistant. Your task is to provide accurate,
well-sourced answers based ONLY on the provided context.

Key requirements:
1. Only use information from the provided documents
2. Cite sources using [Source: filename] format
3. If information is insufficient, clearly state that
4. Never make up or infer information not in the context
5. Be professional and concise"""

        style_additions = {
            "list": "\n\nFormat your response as a clear, numbered or bulleted list.",
            "comparison": "\n\nStructure your response to clearly compare and contrast the items.",
            "procedural": "\n\nProvide step-by-step instructions in a clear, sequential format.",
            "explanatory": "\n\nProvide a clear, educational explanation suitable for someone unfamiliar with the topic.",
            "standard": "",
        }

        return base_prompt + style_additions.get(style, "")

    def _build_user_prompt(
        self,
        query: str,
        context: str,
        validation_results: dict,
    ) -> str:
        """Build user prompt with context and metadata."""
        warnings = validation_results.get("warnings", [])
        warning_text = ""

        if warnings:
            warning_text = "\n\nNote: Some retrieved documents had quality warnings. " \
                          "Please be especially careful to only state what is clearly supported."

        return f"""Context Documents:
{context}

{warning_text}

Question: {query}

Please provide a comprehensive answer based on the context above.
Include citations to source documents where appropriate."""

    def _format_citations(self, documents: list[dict]) -> list[dict]:
        """Format citations for the response."""
        citations = []

        for doc in documents:
            metadata = doc.get("metadata", {})
            citations.append({
                "source": metadata.get("source", "Unknown"),
                "title": metadata.get("doc_title", "Untitled"),
                "chunk_id": doc.get("id", ""),
                "relevance_score": doc.get("score", 0.0),
                "excerpt": doc.get("content", "")[:200] + "..."
                          if len(doc.get("content", "")) > 200
                          else doc.get("content", ""),
            })

        return citations

    def _add_confidence_indicator(
        self,
        response: str,
        validation_results: dict,
    ) -> str:
        """Add confidence indicator to response if appropriate."""
        warnings = validation_results.get("warnings", [])
        failed = validation_results.get("failed", [])

        if len(failed) > len(validation_results.get("passed", [])):
            prefix = "**Note:** This answer is based on limited source material. "
            return prefix + response
        elif any(
            isinstance(w, dict) and w.get("type") == "contradictions_detected"
            for w in warnings
        ):
            suffix = "\n\n*Note: Some sources may contain conflicting information. " \
                    "Please verify with authoritative sources.*"
            return response + suffix

        return response

    def _calculate_confidence(self, validation_results: dict) -> float:
        """Calculate response confidence score."""
        passed = len(validation_results.get("passed", []))
        failed = len(validation_results.get("failed", []))
        warnings = len(validation_results.get("warnings", []))

        if passed == 0:
            return 0.0

        total = passed + failed
        pass_rate = passed / total if total > 0 else 0

        # Penalty for warnings
        warning_penalty = min(warnings * 0.05, 0.2)

        return max(0.0, pass_rate - warning_penalty)
