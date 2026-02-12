"""
FastAPI application for Enterprise RAG Assistant.

Provides RESTful API for:
- Document ingestion
- RAG queries
- Agentic workflow
- User management
- Audit log access
"""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..core.config import get_settings, Settings
from ..core.auth import RoleManager, User, Role, Permission
from ..core.logging import get_audit_logger, AuditLogger
from ..retrieval.vector_store import get_vector_store, VectorStore
from ..retrieval.embeddings import get_embedding_service
from ..ingestion.pipeline import IngestionPipeline
from ..agents.orchestrator import AgentOrchestrator


# Global instances
_vector_store: Optional[VectorStore] = None
_role_manager: Optional[RoleManager] = None
_orchestrator: Optional[AgentOrchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _vector_store, _role_manager, _orchestrator

    # Startup
    settings = get_settings()

    # Initialize components
    _vector_store = get_vector_store()
    _role_manager = RoleManager()
    _orchestrator = AgentOrchestrator(
        vector_store=_vector_store,
        role_manager=_role_manager,
    )

    yield

    # Shutdown
    if _vector_store and settings.vector_store_path:
        _vector_store.save(settings.vector_store_path)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Enterprise RAG + Agentic AI Knowledge Assistant API",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app


app = create_app()


# Dependency injection
def get_vector_store_dep() -> VectorStore:
    if _vector_store is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    return _vector_store


def get_role_manager_dep() -> RoleManager:
    if _role_manager is None:
        raise HTTPException(status_code=503, detail="Role manager not initialized")
    return _role_manager


def get_orchestrator_dep() -> AgentOrchestrator:
    if _orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized")
    return _orchestrator


def get_current_user(
    x_user_id: Optional[str] = Header(None, alias="X-User-ID"),
    role_manager: RoleManager = Depends(get_role_manager_dep),
) -> User:
    """Get current user from request headers."""
    if not x_user_id:
        # Return default user for demo
        return User(
            id="anonymous",
            username="anonymous",
            role=Role.STUDENT,
        )

    user = role_manager.get_user(x_user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


# Request/Response Models
class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    query: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = None
    use_agents: bool = Field(default=True, description="Use agentic workflow")


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    query: str
    response: str
    citations: list[dict]
    confidence: float
    processing_time_ms: float
    documents_retrieved: int
    agent_workflow: Optional[list[dict]] = None


class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    file_path: str
    classification: str = Field(default="public")


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    document_id: str
    source: str
    chunks_created: int
    status: str
    processing_time_ms: float
    error_message: Optional[str] = None


class UserResponse(BaseModel):
    """Response model for user information."""
    id: str
    username: str
    role: str
    permissions: list[str]


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information."""
    settings = get_settings()
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs_url": "/docs",
    }


@app.get("/health")
async def health_check(vector_store: VectorStore = Depends(get_vector_store_dep)):
    """Health check endpoint."""
    return {
        "status": "healthy",
        "vector_store_documents": vector_store.count,
    }


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    user: User = Depends(get_current_user),
    orchestrator: AgentOrchestrator = Depends(get_orchestrator_dep),
):
    """
    Execute a RAG query.

    Uses the agentic workflow by default:
    1. RetrievalAgent - Fetches relevant documents
    2. ValidationAgent - Validates content quality
    3. ResponseAgent - Generates formatted response
    """
    if request.use_agents:
        # Use agentic workflow
        result = await orchestrator.process_query(
            query=request.query,
            user=user,
            session_id=request.session_id,
        )

        return QueryResponse(
            query=result.query,
            response=result.response,
            citations=result.citations,
            confidence=result.confidence,
            processing_time_ms=result.total_time_ms,
            documents_retrieved=result.documents_retrieved,
            agent_workflow=result.agent_results,
        )
    else:
        # Direct RAG without agents (simpler path)
        from ..retrieval.rag import RAGPipeline

        pipeline = RAGPipeline(
            vector_store=_vector_store,
            role_manager=_role_manager,
        )
        result = pipeline.query(
            query=request.query,
            user=user,
            session_id=request.session_id,
        )

        return QueryResponse(
            query=result.query,
            response=result.answer,
            citations=[c.model_dump() for c in result.citations],
            confidence=0.8,  # Default confidence for non-agentic
            processing_time_ms=result.total_time_ms,
            documents_retrieved=result.chunks_retrieved,
            agent_workflow=None,
        )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: IngestRequest,
    user: User = Depends(get_current_user),
    vector_store: VectorStore = Depends(get_vector_store_dep),
):
    """
    Ingest a document into the knowledge base.

    Requires write permission (staff or admin role).
    """
    # Check permission
    if not user.has_permission(Permission.WRITE_DOCUMENTS):
        raise HTTPException(
            status_code=403,
            detail="User lacks permission to ingest documents",
        )

    pipeline = IngestionPipeline(vector_store=vector_store)

    result = pipeline.ingest_file(
        file_path=request.file_path,
        classification=request.classification,
        user_id=user.id,
    )

    return IngestResponse(
        document_id=result.document_id,
        source=result.source,
        chunks_created=result.chunks_created,
        status=result.status,
        processing_time_ms=result.processing_time_ms,
        error_message=result.error_message,
    )


@app.get("/user/me", response_model=UserResponse)
async def get_me(user: User = Depends(get_current_user)):
    """Get current user information."""
    return UserResponse(
        id=user.id,
        username=user.username,
        role=user.role.value,
        permissions=[p.value for p in user.permissions],
    )


@app.get("/users")
async def list_users(
    user: User = Depends(get_current_user),
    role_manager: RoleManager = Depends(get_role_manager_dep),
):
    """
    List all users. Requires admin role.
    """
    if not user.has_permission(Permission.MANAGE_USERS):
        raise HTTPException(
            status_code=403,
            detail="User lacks permission to view users",
        )

    users = role_manager.list_users()
    return [
        {
            "id": u.id,
            "username": u.username,
            "role": u.role.value,
            "active": u.active,
        }
        for u in users
    ]


@app.get("/audit/logs")
async def get_audit_logs(
    user: User = Depends(get_current_user),
    limit: int = Query(default=100, le=1000),
    event_type: Optional[str] = None,
):
    """
    Retrieve audit logs. Requires admin role.
    """
    if not user.has_permission(Permission.VIEW_AUDIT_LOGS):
        raise HTTPException(
            status_code=403,
            detail="User lacks permission to view audit logs",
        )

    audit_logger = get_audit_logger()
    logs = audit_logger.get_logs(
        limit=limit,
        event_type=event_type,
    )

    return {"logs": logs, "count": len(logs)}


@app.get("/stats")
async def get_stats(
    vector_store: VectorStore = Depends(get_vector_store_dep),
    orchestrator: AgentOrchestrator = Depends(get_orchestrator_dep),
):
    """Get system statistics."""
    settings = get_settings()

    return {
        "vector_store": {
            "type": settings.vector_store_type.value,
            "document_count": vector_store.count,
        },
        "llm": {
            "provider": settings.llm_provider.value,
            "model": settings.llm_model,
        },
        "agents": orchestrator.get_agent_info(),
        "settings": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval_top_k": settings.retrieval_top_k,
            "rbac_enabled": settings.enable_rbac,
            "audit_logging_enabled": settings.enable_audit_logging,
        },
    }


@app.get("/agents")
async def get_agents(
    orchestrator: AgentOrchestrator = Depends(get_orchestrator_dep),
):
    """Get information about available agents."""
    return orchestrator.get_agent_info()
