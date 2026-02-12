"""
Base agent class and shared types for the agentic workflow.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Optional
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    """Status of agent execution."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentResult(BaseModel):
    """Result from agent execution."""

    agent_name: str = Field(..., description="Name of the agent")
    status: AgentStatus = Field(default=AgentStatus.SUCCESS)
    output: Any = Field(default=None, description="Agent's output data")
    reasoning: str = Field(default="", description="Agent's reasoning/explanation")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidence score"
    )
    execution_time_ms: float = Field(default=0.0)
    error_message: Optional[str] = Field(default=None)
    metadata: dict = Field(default_factory=dict)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def succeeded(self) -> bool:
        return self.status == AgentStatus.SUCCESS


class AgentContext(BaseModel):
    """Shared context passed between agents."""

    query: str = Field(..., description="Original user query")
    user_id: Optional[str] = Field(default=None)
    user_role: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default=None)

    # Accumulated data from agents
    retrieved_documents: list[dict] = Field(default_factory=list)
    validated_documents: list[dict] = Field(default_factory=list)
    validation_results: dict = Field(default_factory=dict)
    final_response: Optional[str] = Field(default=None)
    citations: list[dict] = Field(default_factory=list)

    # Agent execution history
    agent_results: list[AgentResult] = Field(default_factory=list)
    current_step: int = Field(default=0)

    # Metadata
    metadata: dict = Field(default_factory=dict)


class BaseAgent(ABC):
    """
    Abstract base class for agents.

    All agents must implement:
    - name: Unique identifier for the agent
    - execute: Main execution logic

    Agents receive context and return results that update the context.
    """

    def __init__(self):
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        """Agent's unique name."""
        return self._name

    @abstractmethod
    async def execute(self, context: AgentContext) -> AgentResult:
        """
        Execute the agent's task.

        Args:
            context: Shared context with query and accumulated data

        Returns:
            AgentResult with output and status
        """
        pass

    def should_run(self, context: AgentContext) -> bool:
        """
        Determine if this agent should run.
        Override in subclasses for conditional execution.
        """
        return True

    def pre_execute(self, context: AgentContext) -> None:
        """Hook called before execution. Override for setup."""
        pass

    def post_execute(
        self, context: AgentContext, result: AgentResult
    ) -> None:
        """Hook called after execution. Override for cleanup."""
        pass

    async def run(self, context: AgentContext) -> AgentResult:
        """
        Run the agent with pre/post hooks.
        This is the main entry point for agent execution.
        """
        import time

        # Check if should run
        if not self.should_run(context):
            return AgentResult(
                agent_name=self.name,
                status=AgentStatus.SKIPPED,
                reasoning="Agent skipped based on context",
            )

        # Pre-execution hook
        self.pre_execute(context)

        # Execute with timing
        start_time = time.time()
        try:
            result = await self.execute(context)
            result.execution_time_ms = (time.time() - start_time) * 1000
        except Exception as e:
            result = AgentResult(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                error_message=str(e),
                execution_time_ms=(time.time() - start_time) * 1000,
            )

        # Post-execution hook
        self.post_execute(context, result)

        return result


class Tool(BaseModel):
    """Represents a tool available to agents."""

    name: str
    description: str
    parameters: dict = Field(default_factory=dict)

    async def execute(self, **kwargs) -> Any:
        """Execute the tool with given parameters."""
        raise NotImplementedError


class AgentDecision(BaseModel):
    """Represents a decision made by an agent."""

    decision: str = Field(..., description="The decision made")
    reasoning: str = Field(..., description="Reasoning behind the decision")
    confidence: float = Field(default=1.0)
    alternatives_considered: list[str] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
