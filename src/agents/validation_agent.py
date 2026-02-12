"""
Validation Agent - Validates retrieved content quality and relevance.

Responsibilities:
- Content relevance verification
- Hallucination prevention
- Source credibility assessment
- Contradiction detection
"""

from typing import Optional
import re

from .base import BaseAgent, AgentResult, AgentContext, AgentStatus, AgentDecision


class ValidationAgent(BaseAgent):
    """
    Validates retrieved documents before response generation.

    Features:
    - Relevance scoring
    - Content quality assessment
    - Contradiction detection
    - Source verification
    """

    def __init__(
        self,
        min_relevance_score: float = 0.25,
        max_documents: int = 5,
        require_multiple_sources: bool = False,
    ):
        super().__init__()
        self.min_relevance_score = min_relevance_score
        self.max_documents = max_documents
        self.require_multiple_sources = require_multiple_sources

    def should_run(self, context: AgentContext) -> bool:
        """Only run if documents were retrieved."""
        return len(context.retrieved_documents) > 0

    async def execute(self, context: AgentContext) -> AgentResult:
        """
        Validate retrieved documents for quality and relevance.
        """
        decisions = []
        validation_results = {
            "passed": [],
            "failed": [],
            "warnings": [],
        }

        # Step 1: Check document count
        doc_count = len(context.retrieved_documents)
        if doc_count == 0:
            return AgentResult(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                output={"error": "No documents to validate"},
                reasoning="No documents were retrieved for validation",
                confidence=0.0,
            )

        decisions.append(AgentDecision(
            decision=f"Validating {doc_count} documents",
            reasoning=f"Received {doc_count} documents from retrieval",
        ))

        # Step 2: Validate each document
        validated_docs = []
        for doc in context.retrieved_documents:
            validation = self._validate_document(doc, context.query)

            if validation["passed"]:
                validated_docs.append({
                    **doc,
                    "validation": validation,
                })
                validation_results["passed"].append(doc["id"])
            else:
                validation_results["failed"].append({
                    "id": doc["id"],
                    "reasons": validation["issues"],
                })

            if validation["warnings"]:
                validation_results["warnings"].extend(validation["warnings"])

        decisions.append(AgentDecision(
            decision=f"{len(validated_docs)}/{doc_count} documents passed validation",
            reasoning=f"Filtered based on relevance and quality checks",
            confidence=len(validated_docs) / doc_count if doc_count > 0 else 0,
        ))

        # Step 3: Check for contradictions
        contradictions = self._detect_contradictions(validated_docs)
        if contradictions:
            validation_results["warnings"].append({
                "type": "contradictions_detected",
                "details": contradictions,
            })
            decisions.append(AgentDecision(
                decision="Potential contradictions detected",
                reasoning="Some documents may contain conflicting information",
                confidence=0.7,
            ))

        # Step 4: Check source diversity (if required)
        if self.require_multiple_sources:
            sources = set(
                doc.get("metadata", {}).get("source", "unknown")
                for doc in validated_docs
            )
            if len(sources) < 2:
                validation_results["warnings"].append({
                    "type": "single_source",
                    "message": "All information comes from a single source",
                })

        # Step 5: Limit to max documents
        final_docs = validated_docs[:self.max_documents]

        # Step 6: Calculate overall confidence
        confidence = self._calculate_confidence(
            validated_docs, context.retrieved_documents, contradictions
        )

        # Update context
        context.validated_documents = final_docs
        context.validation_results = validation_results

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.SUCCESS,
            output={
                "validated_documents": final_docs,
                "validation_summary": validation_results,
                "documents_passed": len(validated_docs),
                "documents_failed": len(validation_results["failed"]),
                "warnings_count": len(validation_results["warnings"]),
            },
            reasoning=f"Validated {len(validated_docs)} documents, "
                      f"{len(validation_results['warnings'])} warnings",
            confidence=confidence,
            metadata={
                "decisions": [d.model_dump() for d in decisions],
            },
        )

    def _validate_document(self, doc: dict, query: str) -> dict:
        """
        Validate a single document.

        Returns:
            dict with 'passed', 'score', 'issues', 'warnings'
        """
        issues = []
        warnings = []
        score = doc.get("score", 0.5)

        # Check 1: Relevance score
        if score < self.min_relevance_score:
            issues.append(f"Low relevance score: {score:.2f}")

        # Check 2: Content quality
        content = doc.get("content", "")
        if len(content) < 50:
            issues.append("Content too short")
        elif len(content) > 10000:
            warnings.append("Very long content - may need summarization")

        # Check 3: Query term presence
        query_terms = set(query.lower().split())
        content_lower = content.lower()
        matched_terms = sum(1 for term in query_terms if term in content_lower)
        term_coverage = matched_terms / len(query_terms) if query_terms else 0

        if term_coverage < 0.2:
            warnings.append(f"Low query term coverage: {term_coverage:.0%}")

        # Check 4: Content coherence (basic)
        if self._has_truncation_markers(content):
            warnings.append("Content may be truncated")

        # Check 5: Source metadata
        metadata = doc.get("metadata", {})
        if not metadata.get("source"):
            warnings.append("Missing source information")

        return {
            "passed": len(issues) == 0,
            "score": score,
            "issues": issues,
            "warnings": warnings,
            "term_coverage": term_coverage,
        }

    def _has_truncation_markers(self, content: str) -> bool:
        """Check if content appears truncated."""
        truncation_markers = ["...", "[...]", "(continued)", "[truncated]"]
        return any(marker in content for marker in truncation_markers)

    def _detect_contradictions(self, documents: list[dict]) -> list[dict]:
        """
        Detect potential contradictions between documents.
        Uses simple heuristics for demonstration.
        """
        contradictions = []

        # Look for negation patterns that might indicate contradiction
        negation_patterns = [
            (r"\bnot\b", r"\bis\b"),
            (r"\bnever\b", r"\balways\b"),
            (r"\bno\b", r"\byes\b"),
            (r"\bcannot\b", r"\bcan\b"),
        ]

        for i, doc1 in enumerate(documents):
            for j, doc2 in enumerate(documents[i+1:], i+1):
                content1 = doc1.get("content", "").lower()
                content2 = doc2.get("content", "").lower()

                # Check for opposing statements (simplified)
                for neg, pos in negation_patterns:
                    if (re.search(neg, content1) and re.search(pos, content2)) or \
                       (re.search(pos, content1) and re.search(neg, content2)):
                        # Check if they're discussing the same topic
                        overlap = self._content_overlap(content1, content2)
                        if overlap > 0.3:
                            contradictions.append({
                                "doc1_id": doc1.get("id"),
                                "doc2_id": doc2.get("id"),
                                "type": "potential_negation",
                                "overlap": overlap,
                            })
                            break

        return contradictions

    def _content_overlap(self, content1: str, content2: str) -> float:
        """Calculate content overlap between two documents."""
        words1 = set(content1.split())
        words2 = set(content2.split())

        if not words1 or not words2:
            return 0.0

        intersection = words1 & words2
        union = words1 | words2

        return len(intersection) / len(union)

    def _calculate_confidence(
        self,
        validated: list[dict],
        original: list[dict],
        contradictions: list[dict],
    ) -> float:
        """Calculate overall validation confidence."""
        if not original:
            return 0.0

        # Base confidence from pass rate
        pass_rate = len(validated) / len(original)

        # Penalty for contradictions
        contradiction_penalty = min(len(contradictions) * 0.1, 0.3)

        # Average relevance score boost
        avg_score = (
            sum(doc.get("score", 0.5) for doc in validated) / len(validated)
            if validated else 0.5
        )

        confidence = (pass_rate * 0.5 + avg_score * 0.5) - contradiction_penalty
        return max(0.0, min(1.0, confidence))
