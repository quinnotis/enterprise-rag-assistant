# Architecture Documentation

## System Overview

The Enterprise RAG + Agentic AI Knowledge Assistant is a production-ready system designed for enterprise document retrieval and intelligent question answering. It combines Retrieval-Augmented Generation (RAG) with a multi-agent architecture to deliver accurate, cited responses.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Frontend (Streamlit)                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                  │
│  │  Chat UI     │  │  Role Demo   │  │  Workflow    │                  │
│  │              │  │  Selector    │  │  Visualizer  │                  │
│  └──────────────┘  └──────────────┘  └──────────────┘                  │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ HTTP/REST
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         FastAPI Backend                                  │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                     API Layer (/api)                              │  │
│  │  - /query      - RAG queries with optional agentic workflow      │  │
│  │  - /ingest     - Document ingestion                              │  │
│  │  - /users      - User management                                 │  │
│  │  - /audit      - Audit log access                                │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                 │                                       │
│                                 ▼                                       │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                  Agent Orchestrator                               │  │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐                  │  │
│  │  │ Retrieval  │→ │ Validation │→ │  Response  │                  │  │
│  │  │   Agent    │  │   Agent    │  │   Agent    │                  │  │
│  │  └────────────┘  └────────────┘  └────────────┘                  │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                 │                                       │
│           ┌─────────────────────┼─────────────────────┐                │
│           ▼                     ▼                     ▼                │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐           │
│  │   Retrieval    │  │      Core      │  │   Ingestion    │           │
│  │   - Embeddings │  │   - Config     │  │   - Loader     │           │
│  │   - VectorStore│  │   - Auth/RBAC  │  │   - Chunker    │           │
│  │   - RAG        │  │   - Logging    │  │   - Pipeline   │           │
│  └────────────────┘  └────────────────┘  └────────────────┘           │
└─────────────────────────────────────────────────────────────────────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            ▼                    ▼                    ▼
    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │ Vector Store │     │  LLM Provider │     │  Audit Logs  │
    │ FAISS/Chroma │     │ OpenAI/Bedrock│     │    JSONL     │
    └──────────────┘     └──────────────┘     └──────────────┘
```

## Component Details

### 1. Frontend Layer (Streamlit)

**Purpose:** Provides interactive user interface for document queries.

**Features:**
- Real-time chat interface
- Role-based user simulation
- Citation display
- Agent workflow visualization
- System status monitoring

### 2. API Layer (FastAPI)

**Purpose:** RESTful API for all system operations.

**Endpoints:**
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/query` | POST | Execute RAG query |
| `/ingest` | POST | Ingest documents |
| `/users` | GET | List users |
| `/audit/logs` | GET | View audit logs |
| `/health` | GET | Health check |

### 3. Agent Orchestrator

**Purpose:** Coordinates the multi-agent workflow.

**Agent Pipeline:**

1. **RetrievalAgent**
   - Query analysis and expansion
   - Multi-strategy retrieval (semantic, keyword, hybrid)
   - Role-based document filtering
   - Context window optimization

2. **ValidationAgent**
   - Relevance scoring
   - Content quality assessment
   - Contradiction detection
   - Source verification

3. **ResponseAgent**
   - LLM-based response generation
   - Citation formatting
   - Confidence-aware language
   - Structured output

### 4. Retrieval Module

**Components:**
- **EmbeddingService:** Vendor-neutral embedding generation (OpenAI, Bedrock, HuggingFace)
- **VectorStore:** Document storage and similarity search (FAISS, Chroma)
- **RAGPipeline:** End-to-end retrieval and generation

### 5. Core Module

**Components:**
- **Config:** Environment-based configuration with Pydantic
- **Auth/RBAC:** Role-based access control (student, staff, admin)
- **Logging:** Structured audit logging for compliance

### 6. Ingestion Module

**Components:**
- **DocumentLoader:** Multi-format document loading (PDF, MD, CSV, TXT)
- **DocumentChunker:** Intelligent chunking strategies
- **IngestionPipeline:** End-to-end document processing

## Data Flow

### Query Flow

```
1. User submits query via frontend
2. API receives request with user context
3. Orchestrator initializes agent context
4. RetrievalAgent:
   - Analyzes query complexity
   - Selects retrieval strategy
   - Fetches documents from vector store
   - Applies RBAC filters
5. ValidationAgent:
   - Validates document relevance
   - Checks for contradictions
   - Filters low-quality results
6. ResponseAgent:
   - Builds context from validated docs
   - Generates response via LLM
   - Formats citations
7. Response returned with citations and metrics
8. Audit log entry created
```

### Ingestion Flow

```
1. Document submitted for ingestion
2. DocumentLoader detects file type
3. Content extracted and metadata captured
4. DocumentChunker splits content
5. EmbeddingService generates vectors
6. VectorStore indexes chunks
7. Audit log entry created
```

## Security Architecture

### Authentication & Authorization

- User identity passed via `X-User-ID` header
- Role-based permission system
- Document classification levels (public, internal, confidential)

### Permission Matrix

| Permission | Student | Staff | Admin |
|------------|---------|-------|-------|
| Read Public | ✓ | ✓ | ✓ |
| Read Internal | ✗ | ✓ | ✓ |
| Read Confidential | ✗ | ✗ | ✓ |
| Write Documents | ✗ | ✓ | ✓ |
| View Audit Logs | ✗ | ✗ | ✓ |
| Manage Users | ✗ | ✗ | ✓ |

### Audit Logging

All operations are logged with:
- Timestamp
- User ID and role
- Action type
- Request/response details
- Latency metrics

## Scalability Considerations

### Horizontal Scaling

- Stateless API design allows multiple instances
- Vector store can be distributed (Chroma cluster, FAISS with sharding)
- LLM calls can be load-balanced

### Performance Optimization

- Embedding caching for repeated queries
- Vector store persistence for fast startup
- Async agent execution
- Connection pooling for LLM providers

## Technology Stack

| Layer | Technology |
|-------|------------|
| Frontend | Streamlit |
| API | FastAPI, Uvicorn |
| LLM | OpenAI GPT-4, Anthropic Claude, AWS Bedrock |
| Embeddings | OpenAI, HuggingFace, Titan |
| Vector Store | FAISS, ChromaDB |
| Configuration | Pydantic Settings |
| Containerization | Docker, Docker Compose |

## Deployment Options

1. **Local Development:** `uvicorn src.api.main:app --reload`
2. **Docker Compose:** `docker-compose up`
3. **Kubernetes:** Helm charts available (enterprise deployment)
4. **Cloud Managed:** AWS ECS, Azure Container Apps, GCP Cloud Run
