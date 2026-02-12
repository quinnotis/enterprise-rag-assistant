"""
Retrieval Agent - Handles intelligent document retrieval.

Responsibilities:
- Query analysis and expansion
- Multi-strategy retrieval (semantic, keyword, hybrid)
- Result ranking and deduplication
- Context window optimization
"""

from typing import Optional
import asyncio

from .base import BaseAgent, AgentResult, AgentContext, AgentStatus, AgentDecision
from ..retrieval.vector_store import VectorStore, SearchResult
from ..retrieval.embeddings import EmbeddingService
from ..core.config import get_settings
from ..core.auth import RoleManager, DocumentAccessFilter


class RetrievalAgent(BaseAgent):
    """
    Intelligent retrieval agent that optimizes document selection.

    Features:
    - Query understanding and expansion
    - Multi-pass retrieval for complex queries
    - Relevance scoring and filtering
    - Role-based access enforcement
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: Optional[EmbeddingService] = None,
        role_manager: Optional[RoleManager] = None,
        top_k: int = 10,
        relevance_threshold: float = 0.3,
    ):
        super().__init__()
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.role_manager = role_manager or RoleManager()
        self.access_filter = DocumentAccessFilter(self.role_manager)
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.settings = get_settings()

    async def execute(self, context: AgentContext) -> AgentResult:
        """
        Execute retrieval with intelligent query handling.
        """
        decisions = []

        # Step 1: Analyze query
        query_analysis = self._analyze_query(context.query)
        decisions.append(AgentDecision(
            decision=f"Query type: {query_analysis['type']}",
            reasoning=query_analysis['reasoning'],
            confidence=query_analysis['confidence'],
        ))

        # Step 2: Determine retrieval strategy
        strategy = self._select_strategy(query_analysis)
        decisions.append(AgentDecision(
            decision=f"Using {strategy} retrieval strategy",
            reasoning=f"Based on query complexity and type",
        ))

        # Step 3: Build access filter
        access_filter = None
        if context.user_id and self.settings.enable_rbac:
            access_filter = self.access_filter.get_retrieval_filter(context.user_id)
            decisions.append(AgentDecision(
                decision=f"Applied access filter for role: {context.user_role}",
                reasoning="Enforcing role-based document access",
            ))

        # Step 4: Execute retrieval
        if strategy == "multi_query":
            results = await self._multi_query_retrieval(
                context.query, query_analysis, access_filter
            )
        elif strategy == "hierarchical":
            results = await self._hierarchical_retrieval(
                context.query, access_filter
            )
        else:
            results = await self._standard_retrieval(
                context.query, access_filter
            )

        # Step 5: Filter and rank results
        filtered_results = self._filter_results(results)
        ranked_results = self._rank_results(filtered_results, context.query)

        # Step 6: Optimize context window
        final_results = self._optimize_context_window(ranked_results)

        # Update context with retrieved documents
        context.retrieved_documents = [r.to_dict() for r in final_results]

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.SUCCESS,
            output={
                "documents": [r.to_dict() for r in final_results],
                "total_retrieved": len(results),
                "after_filtering": len(filtered_results),
                "final_count": len(final_results),
                "strategy_used": strategy,
            },
            reasoning=f"Retrieved {len(final_results)} relevant documents using {strategy} strategy",
            confidence=self._calculate_confidence(final_results),
            metadata={
                "decisions": [d.model_dump() for d in decisions],
                "query_analysis": query_analysis,
            },
        )

    def _analyze_query(self, query: str) -> dict:
        """Analyze query to determine retrieval approach."""
        words = query.lower().split()
        word_count = len(words)

        # Detect query type
        is_question = any(
            query.lower().startswith(w)
            for w in ["what", "how", "why", "when", "where", "who", "which", "can", "does", "is"]
        )
        is_comparison = any(w in words for w in ["compare", "difference", "versus", "vs", "between"])
        is_list_request = any(w in words for w in ["list", "enumerate", "all", "every"])
        has_multiple_parts = " and " in query.lower() or "," in query

        # Determine complexity
        if has_multiple_parts or is_comparison:
            query_type = "complex"
            confidence = 0.7
        elif is_list_request:
            query_type = "exhaustive"
            confidence = 0.8
        elif is_question and word_count < 10:
            query_type = "simple"
            confidence = 0.9
        else:
            query_type = "standard"
            confidence = 0.85

        return {
            "type": query_type,
            "is_question": is_question,
            "is_comparison": is_comparison,
            "is_list_request": is_list_request,
            "has_multiple_parts": has_multiple_parts,
            "word_count": word_count,
            "confidence": confidence,
            "reasoning": f"Query classified as {query_type} based on structure analysis",
        }

    def _select_strategy(self, query_analysis: dict) -> str:
        """Select retrieval strategy based on query analysis."""
        if query_analysis["type"] == "complex" or query_analysis["has_multiple_parts"]:
            return "multi_query"
        elif query_analysis["is_comparison"]:
            return "hierarchical"
        elif query_analysis["is_list_request"]:
            return "exhaustive"
        else:
            return "standard"

    async def _standard_retrieval(
        self, query: str, filter_dict: Optional[dict]
    ) -> list[SearchResult]:
        """Standard single-query retrieval."""
        return self.vector_store.search(
            query=query,
            k=self.top_k,
            filter=filter_dict,
        )

    async def _multi_query_retrieval(
        self,
        query: str,
        analysis: dict,
        filter_dict: Optional[dict],
    ) -> list[SearchResult]:
        """
        Multi-query retrieval for complex queries.
        Generates sub-queries and combines results.
        """
        # Generate sub-queries
        sub_queries = self._generate_sub_queries(query, analysis)

        # Execute all queries
        all_results = []
        for sub_query in sub_queries:
            results = self.vector_store.search(
                query=sub_query,
                k=self.top_k // len(sub_queries) + 1,
                filter=filter_dict,
            )
            all_results.extend(results)

        # Deduplicate
        seen_ids = set()
        unique_results = []
        for r in all_results:
            if r.id not in seen_ids:
                seen_ids.add(r.id)
                unique_results.append(r)

        return unique_results

    async def _hierarchical_retrieval(
        self, query: str, filter_dict: Optional[dict]
    ) -> list[SearchResult]:
        """
        Hierarchical retrieval for comparison queries.
        First retrieves broadly, then narrows down.
        """
        # First pass: broad retrieval
        broad_results = self.vector_store.search(
            query=query,
            k=self.top_k * 2,
            filter=filter_dict,
        )

        # Second pass: refine with higher threshold
        if len(broad_results) > self.top_k:
            return sorted(
                broad_results,
                key=lambda x: x.score,
                reverse=True
            )[:self.top_k]

        return broad_results

    def _generate_sub_queries(self, query: str, analysis: dict) -> list[str]:
        """Generate sub-queries for complex queries."""
        sub_queries = [query]  # Always include original

        # Split on "and" or comma
        if " and " in query.lower():
            parts = query.lower().split(" and ")
            sub_queries.extend(parts)
        elif "," in query:
            parts = [p.strip() for p in query.split(",")]
            sub_queries.extend(parts)

        return sub_queries[:5]  # Limit sub-queries

    def _filter_results(self, results: list[SearchResult]) -> list[SearchResult]:
        """Filter results by relevance threshold."""
        return [r for r in results if r.score >= self.relevance_threshold]

    def _rank_results(
        self, results: list[SearchResult], query: str
    ) -> list[SearchResult]:
        """Re-rank results for optimal ordering."""
        # Sort by score descending
        return sorted(results, key=lambda x: x.score, reverse=True)

    def _optimize_context_window(
        self, results: list[SearchResult], max_tokens: int = 4000
    ) -> list[SearchResult]:
        """
        Optimize results to fit within context window.
        Prioritizes high-scoring, diverse results.
        """
        # Estimate tokens (rough: 4 chars per token)
        estimated_tokens = 0
        optimized = []

        for result in results:
            result_tokens = len(result.content) // 4
            if estimated_tokens + result_tokens <= max_tokens:
                optimized.append(result)
                estimated_tokens += result_tokens
            elif len(optimized) == 0:
                # Always include at least one result
                optimized.append(result)
                break

        return optimized

    def _calculate_confidence(self, results: list[SearchResult]) -> float:
        """Calculate confidence based on retrieval quality."""
        if not results:
            return 0.0

        avg_score = sum(r.score for r in results) / len(results)
        coverage = min(len(results) / self.top_k, 1.0)

        return (avg_score * 0.7 + coverage * 0.3)
