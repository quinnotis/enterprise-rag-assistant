"""
Agent Orchestrator - Coordinates the multi-agent workflow.

Manages the execution flow:
1. RetrievalAgent -> Fetch relevant documents
2. ValidationAgent -> Validate content quality
3. ResponseAgent -> Generate formatted response
"""

import time
from typing import Optional

from pydantic import BaseModel, Field

from .base import BaseAgent, AgentResult, AgentContext, AgentStatus
from .retrieval_agent import RetrievalAgent
from .validation_agent import ValidationAgent
from .response_agent import ResponseAgent
from ..retrieval.vector_store import VectorStore
from ..core.auth import RoleManager, User
from ..core.logging import get_audit_logger
from ..core.config import get_settings


class WorkflowResult(BaseModel):
    """Result from the complete agent workflow."""

    query: str
    response: str
    citations: list[dict] = Field(default_factory=list)
    agent_results: list[dict] = Field(default_factory=list)
    total_time_ms: float
    success: bool
    error_message: Optional[str] = None
    confidence: float = Field(default=0.0)

    # Metrics
    retrieval_time_ms: float = 0.0
    validation_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    documents_retrieved: int = 0
    documents_validated: int = 0


class AgentOrchestrator:
    """
    Orchestrates the multi-agent RAG workflow.

    The workflow consists of three specialized agents:
    1. RetrievalAgent: Intelligent document retrieval
    2. ValidationAgent: Content quality validation
    3. ResponseAgent: Response generation with citations

    Example:
        orchestrator = AgentOrchestrator(vector_store=store)
        result = await orchestrator.process_query(
            query="What is the refund policy?",
            user=current_user,
        )
    """

    def __init__(
        self,
        vector_store: VectorStore,
        role_manager: Optional[RoleManager] = None,
    ):
        self.settings = get_settings()
        self.vector_store = vector_store
        self.role_manager = role_manager or RoleManager()
        self.audit_logger = get_audit_logger()

        # Initialize agents
        self.retrieval_agent = RetrievalAgent(
            vector_store=vector_store,
            role_manager=role_manager,
        )
        self.validation_agent = ValidationAgent()
        self.response_agent = ResponseAgent()

        # Agent pipeline order
        self._agents: list[BaseAgent] = [
            self.retrieval_agent,
            self.validation_agent,
            self.response_agent,
        ]

    async def process_query(
        self,
        query: str,
        user: Optional[User] = None,
        session_id: Optional[str] = None,
    ) -> WorkflowResult:
        """
        Process a query through the complete agent workflow.

        Args:
            query: User's question
            user: User making the request
            session_id: Session identifier for tracking

        Returns:
            WorkflowResult with response and metrics
        """
        start_time = time.time()

        # Initialize context
        context = AgentContext(
            query=query,
            user_id=user.id if user else None,
            user_role=user.role.value if user else None,
            session_id=session_id,
        )

        # Execute agent pipeline
        agent_results = []
        current_status = AgentStatus.SUCCESS

        for agent in self._agents:
            result = await agent.run(context)
            agent_results.append(result)
            context.agent_results.append(result)
            context.current_step += 1

            # Check for failures
            if result.status == AgentStatus.FAILED:
                current_status = AgentStatus.FAILED
                break

        total_time = (time.time() - start_time) * 1000

        # Build workflow result
        workflow_result = self._build_workflow_result(
            context=context,
            agent_results=agent_results,
            total_time=total_time,
            success=current_status == AgentStatus.SUCCESS,
        )

        # Log to audit
        if user:
            self._log_workflow(
                context=context,
                result=workflow_result,
                user=user,
                session_id=session_id,
            )

        return workflow_result

    def _build_workflow_result(
        self,
        context: AgentContext,
        agent_results: list[AgentResult],
        total_time: float,
        success: bool,
    ) -> WorkflowResult:
        """Build the final workflow result."""
        # Extract timing metrics
        retrieval_time = 0.0
        validation_time = 0.0
        generation_time = 0.0

        for result in agent_results:
            if "Retrieval" in result.agent_name:
                retrieval_time = result.execution_time_ms
            elif "Validation" in result.agent_name:
                validation_time = result.execution_time_ms
            elif "Response" in result.agent_name:
                generation_time = result.execution_time_ms

        # Calculate overall confidence
        confidence = self._calculate_overall_confidence(agent_results)

        # Get error message if failed
        error_message = None
        for result in agent_results:
            if result.status == AgentStatus.FAILED:
                error_message = result.error_message
                break

        return WorkflowResult(
            query=context.query,
            response=context.final_response or "Unable to generate response.",
            citations=context.citations,
            agent_results=[
                {
                    "agent": r.agent_name,
                    "status": r.status.value,
                    "reasoning": r.reasoning,
                    "confidence": r.confidence,
                    "execution_time_ms": r.execution_time_ms,
                    "error_message": r.error_message,
                }
                for r in agent_results
            ],
            total_time_ms=total_time,
            success=success,
            error_message=error_message,
            confidence=confidence,
            retrieval_time_ms=retrieval_time,
            validation_time_ms=validation_time,
            generation_time_ms=generation_time,
            documents_retrieved=len(context.retrieved_documents),
            documents_validated=len(context.validated_documents),
        )

    def _calculate_overall_confidence(
        self, agent_results: list[AgentResult]
    ) -> float:
        """Calculate overall workflow confidence."""
        if not agent_results:
            return 0.0

        # Weight each agent's confidence
        weights = {
            "RetrievalAgent": 0.3,
            "ValidationAgent": 0.3,
            "ResponseAgent": 0.4,
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for result in agent_results:
            if result.status == AgentStatus.SUCCESS:
                weight = weights.get(result.agent_name, 0.33)
                weighted_sum += result.confidence * weight
                total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _log_workflow(
        self,
        context: AgentContext,
        result: WorkflowResult,
        user: User,
        session_id: Optional[str],
    ) -> None:
        """Log workflow execution to audit log."""
        self.audit_logger.log_agent_workflow(
            user_id=user.id,
            agents_invoked=[r["agent"] for r in result.agent_results],
            decisions={
                "total_confidence": result.confidence,
                "documents_retrieved": result.documents_retrieved,
                "documents_validated": result.documents_validated,
            },
            latency_ms=result.total_time_ms,
            session_id=session_id,
        )

        # Also log the query
        self.audit_logger.log_query(
            user_id=user.id,
            user_role=user.role.value,
            prompt=context.query,
            response=result.response,
            sources=[c.get("source", "") for c in result.citations],
            latency_ms=result.total_time_ms,
            session_id=session_id,
            documents_retrieved=result.documents_retrieved,
            retrieval_scores=[c.get("relevance_score", 0) for c in result.citations],
            agents_invoked=[r["agent"] for r in result.agent_results],
        )

    async def process_batch(
        self,
        queries: list[str],
        user: Optional[User] = None,
        session_id: Optional[str] = None,
    ) -> list[WorkflowResult]:
        """
        Process multiple queries in batch.
        Useful for evaluation and testing.
        """
        results = []
        for query in queries:
            result = await self.process_query(query, user, session_id)
            results.append(result)
        return results

    def get_agent_info(self) -> list[dict]:
        """Get information about registered agents."""
        return [
            {
                "name": agent.name,
                "type": agent.__class__.__name__,
                "description": agent.__doc__ or "No description",
            }
            for agent in self._agents
        ]
