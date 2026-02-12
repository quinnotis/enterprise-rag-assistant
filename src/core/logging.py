"""
Audit logging for compliance and monitoring.
Logs all interactions with prompts, responses, user info, and timestamps.
"""

import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class AuditEntry(BaseModel):
    """Structured audit log entry."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    event_type: str = Field(..., description="Type of event being logged")
    user_id: Optional[str] = Field(default=None, description="User identifier")
    user_role: Optional[str] = Field(default=None, description="User's role")
    session_id: Optional[str] = Field(default=None, description="Session identifier")

    # Request details
    prompt: Optional[str] = Field(default=None, description="User's prompt/query")
    prompt_tokens: Optional[int] = Field(default=None, description="Token count of prompt")

    # Response details
    response: Optional[str] = Field(default=None, description="System response")
    response_tokens: Optional[int] = Field(default=None, description="Token count of response")
    sources_cited: Optional[list[str]] = Field(
        default=None, description="Document sources cited"
    )

    # Retrieval details
    documents_retrieved: Optional[int] = Field(
        default=None, description="Number of documents retrieved"
    )
    retrieval_scores: Optional[list[float]] = Field(
        default=None, description="Similarity scores of retrieved docs"
    )

    # Agent workflow details
    agents_invoked: Optional[list[str]] = Field(
        default=None, description="List of agents invoked"
    )
    agent_decisions: Optional[dict] = Field(
        default=None, description="Decisions made by agents"
    )

    # Performance metrics
    latency_ms: Optional[float] = Field(
        default=None, description="Total request latency in ms"
    )
    llm_latency_ms: Optional[float] = Field(
        default=None, description="LLM call latency in ms"
    )
    retrieval_latency_ms: Optional[float] = Field(
        default=None, description="Retrieval latency in ms"
    )

    # Status
    status: str = Field(default="success", description="Request status")
    error_message: Optional[str] = Field(
        default=None, description="Error message if failed"
    )

    # Additional metadata
    metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Additional metadata"
    )


class AuditLogger:
    """
    Enterprise audit logger with support for multiple backends.

    Logs to JSONL file by default for easy parsing and analysis.
    Can be extended for cloud logging (CloudWatch, Stackdriver, etc.)
    """

    def __init__(
        self,
        log_path: str = "./logs/audit.jsonl",
        enabled: bool = True,
        console_output: bool = False,
    ):
        self.log_path = Path(log_path)
        self.enabled = enabled
        self.console_output = console_output
        self._logger = logging.getLogger("audit")

        if self.enabled:
            self._setup_file_handler()

        if self.console_output:
            self._setup_console_handler()

    def _setup_file_handler(self) -> None:
        """Set up file-based logging."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(
            self.log_path, mode="a", encoding="utf-8"
        )
        file_handler.setLevel(logging.INFO)
        self._logger.addHandler(file_handler)
        self._logger.setLevel(logging.INFO)

    def _setup_console_handler(self) -> None:
        """Set up console output for debugging."""
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - AUDIT - %(message)s"
        )
        console_handler.setFormatter(formatter)
        self._logger.addHandler(console_handler)

    def log(self, entry: AuditEntry) -> None:
        """Log an audit entry."""
        if not self.enabled:
            return

        log_line = entry.model_dump_json()
        self._logger.info(log_line)

    def log_query(
        self,
        user_id: str,
        user_role: str,
        prompt: str,
        response: str,
        sources: list[str],
        latency_ms: float,
        session_id: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Convenience method for logging a query interaction."""
        entry = AuditEntry(
            event_type="query",
            user_id=user_id,
            user_role=user_role,
            session_id=session_id,
            prompt=prompt,
            response=response,
            sources_cited=sources,
            latency_ms=latency_ms,
            **kwargs,
        )
        self.log(entry)
        return entry.id

    def log_document_ingestion(
        self,
        user_id: str,
        document_path: str,
        chunks_created: int,
        status: str = "success",
        error_message: Optional[str] = None,
    ) -> str:
        """Log document ingestion events."""
        entry = AuditEntry(
            event_type="document_ingestion",
            user_id=user_id,
            status=status,
            error_message=error_message,
            metadata={
                "document_path": document_path,
                "chunks_created": chunks_created,
            },
        )
        self.log(entry)
        return entry.id

    def log_agent_workflow(
        self,
        user_id: str,
        agents_invoked: list[str],
        decisions: dict,
        latency_ms: float,
        session_id: Optional[str] = None,
    ) -> str:
        """Log agentic workflow execution."""
        entry = AuditEntry(
            event_type="agent_workflow",
            user_id=user_id,
            session_id=session_id,
            agents_invoked=agents_invoked,
            agent_decisions=decisions,
            latency_ms=latency_ms,
        )
        self.log(entry)
        return entry.id

    def log_access_denied(
        self,
        user_id: str,
        user_role: str,
        requested_action: str,
        reason: str,
    ) -> str:
        """Log access denied events for security monitoring."""
        entry = AuditEntry(
            event_type="access_denied",
            user_id=user_id,
            user_role=user_role,
            status="denied",
            metadata={
                "requested_action": requested_action,
                "reason": reason,
            },
        )
        self.log(entry)
        return entry.id

    def get_logs(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        user_id: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict]:
        """
        Retrieve audit logs with optional filtering.
        Useful for compliance reporting and debugging.
        """
        if not self.log_path.exists():
            return []

        logs = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)

                    # Apply filters
                    if user_id and entry.get("user_id") != user_id:
                        continue
                    if event_type and entry.get("event_type") != event_type:
                        continue
                    if start_time:
                        entry_time = datetime.fromisoformat(entry["timestamp"])
                        if entry_time < start_time:
                            continue
                    if end_time:
                        entry_time = datetime.fromisoformat(entry["timestamp"])
                        if entry_time > end_time:
                            continue

                    logs.append(entry)

                    if len(logs) >= limit:
                        break
                except json.JSONDecodeError:
                    continue

        return logs


@lru_cache()
def get_audit_logger() -> AuditLogger:
    """Get singleton audit logger instance."""
    from .config import get_settings
    settings = get_settings()
    return AuditLogger(
        log_path=settings.audit_log_path,
        enabled=settings.enable_audit_logging,
    )
