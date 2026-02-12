# Enterprise RAG + Agentic AI Knowledge Assistant

A production-ready Retrieval-Augmented Generation (RAG) system with multi-agent architecture, designed for enterprise knowledge management and intelligent document retrieval.

## Overview

This system combines state-of-the-art RAG techniques with an agentic workflow to deliver accurate, well-cited responses from your organization's documents. It features role-based access control, comprehensive audit logging, and vendor-neutral LLM integration.

### Key Features

- **Multi-Agent Architecture**: Three specialized agents (Retrieval, Validation, Response) working in concert
- **Vendor-Neutral LLM Layer**: Supports OpenAI GPT-4, Anthropic Claude, and AWS Bedrock out of the box
- **Enterprise RBAC**: Role-based document access (Student, Staff, Admin)
- **Comprehensive Audit Logging**: Full compliance-ready audit trail
- **Multiple Vector Stores**: FAISS for high-performance, Chroma for ease of use
- **Multi-Format Ingestion**: PDF, Markdown, CSV, and text documents
- **Citation-Style Responses**: Every answer includes source citations

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                        │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                     FastAPI Backend                          │
│  ┌────────────────────────────────────────────────────────┐ │
│  │              Agent Orchestrator                         │ │
│  │  ┌──────────┐   ┌──────────┐   ┌──────────┐           │ │
│  │  │Retrieval │ → │Validation│ → │ Response │           │ │
│  │  │  Agent   │   │  Agent   │   │  Agent   │           │ │
│  │  └──────────┘   └──────────┘   └──────────┘           │ │
│  └────────────────────────────────────────────────────────┘ │
│                           │                                  │
│  ┌────────────┐  ┌────────┴───────┐  ┌─────────────┐       │
│  │ Ingestion  │  │  RAG Pipeline  │  │ RBAC/Auth   │       │
│  │  Pipeline  │  │  + VectorStore │  │ + Audit Log │       │
│  └────────────┘  └────────────────┘  └─────────────┘       │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- API key for your chosen LLM provider (OpenAI, Anthropic, or AWS Bedrock)

### Installation

```bash
# Clone the repository
git clone https://github.com/quinnotis/enterprise-rag-assistant.git
cd enterprise-rag-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

### Running the Application

**Option 1: Local Development**

```bash
# Start the API server
uvicorn src.api.main:app --reload --port 8000

# In another terminal, start the frontend
streamlit run frontend/app.py
```

**Option 2: Docker Compose**

```bash
# Set your API key (example with Anthropic)
export ANTHROPIC_API_KEY=your-key-here

# Start all services
docker-compose up
```

Access the application:
- Frontend: http://localhost:8501
- API Docs: http://localhost:8000/docs

## Usage

### Ingesting Documents

```python
from src.ingestion import IngestionPipeline
from src.retrieval import get_vector_store

# Initialize
vector_store = get_vector_store()
pipeline = IngestionPipeline(vector_store=vector_store)

# Ingest a document
result = pipeline.ingest_file(
    file_path="./docs/policy.pdf",
    classification="internal"  # public, internal, or confidential
)
print(f"Created {result.chunks_created} chunks")
```

### Querying the Knowledge Base

```python
from src.agents import AgentOrchestrator
from src.retrieval import get_vector_store
from src.core.auth import RoleManager, User, Role

# Initialize
vector_store = get_vector_store()
orchestrator = AgentOrchestrator(vector_store=vector_store)

# Create user context
user = User(id="user123", username="alice", role=Role.STAFF)

# Execute query
import asyncio
result = asyncio.run(orchestrator.process_query(
    query="What is the company's remote work policy?",
    user=user
))

print(f"Answer: {result.response}")
print(f"Confidence: {result.confidence:.0%}")
print(f"Citations: {len(result.citations)}")
```

### API Usage

```bash
# Query endpoint
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-User-ID: staff_001" \
  -d '{"query": "What is the vacation policy?", "use_agents": true}'

# Ingest document
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -H "X-User-ID: admin_001" \
  -d '{"file_path": "./docs/handbook.pdf", "classification": "internal"}'
```

## Project Structure

```
enterprise-rag-assistant/
├── src/
│   ├── agents/                 # Multi-agent workflow
│   │   ├── base.py            # Base agent class
│   │   ├── retrieval_agent.py # Document retrieval
│   │   ├── validation_agent.py# Content validation
│   │   ├── response_agent.py  # Response generation
│   │   └── orchestrator.py    # Workflow coordination
│   ├── api/                   # FastAPI backend
│   │   └── main.py           # API endpoints
│   ├── core/                  # Core utilities
│   │   ├── config.py         # Configuration management
│   │   ├── auth.py           # RBAC implementation
│   │   └── logging.py        # Audit logging
│   ├── ingestion/            # Document processing
│   │   ├── loader.py         # Multi-format loading
│   │   ├── chunker.py        # Text chunking
│   │   └── pipeline.py       # Ingestion workflow
│   └── retrieval/            # RAG components
│       ├── embeddings.py     # Embedding service
│       ├── vector_store.py   # FAISS/Chroma stores
│       └── rag.py            # RAG pipeline
├── frontend/
│   └── app.py                # Streamlit UI
├── docs/
│   ├── architecture.md       # System architecture
│   └── threat-model.md       # Security analysis
├── tests/                    # Test suite
├── docker-compose.yml        # Container orchestration
├── Dockerfile               # Container image
└── requirements.txt         # Dependencies
```

## Configuration

Configuration is managed via environment variables or `.env` file:

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM provider (openai, anthropic, bedrock) | openai |
| `LLM_MODEL` | Model identifier (OpenAI) | gpt-4-turbo-preview |
| `OPENAI_API_KEY` | OpenAI API key | - |
| `ANTHROPIC_API_KEY` | Anthropic API key | - |
| `ANTHROPIC_MODEL` | Anthropic model | claude-sonnet-4-20250514 |
| `VECTOR_STORE_TYPE` | Vector store (faiss, chroma) | faiss |
| `ENABLE_RBAC` | Enable role-based access | true |
| `ENABLE_AUDIT_LOGGING` | Enable audit logging | true |

See `src/core/config.py` for complete configuration options.

## Agent Workflow

The system uses a three-agent pipeline:

### 1. Retrieval Agent
- **Purpose**: Intelligent document retrieval
- **Features**: Query analysis, multi-strategy search, RBAC filtering

### 2. Validation Agent
- **Purpose**: Content quality assurance
- **Features**: Relevance scoring, contradiction detection, source verification

### 3. Response Agent
- **Purpose**: Answer generation
- **Features**: LLM integration, citation formatting, confidence scoring

## Security

- **Role-Based Access Control**: Three roles (Student, Staff, Admin) with different document access levels
- **Audit Logging**: All queries and admin actions logged for compliance
- **Secret Management**: API keys via environment variables
- **Input Validation**: Pydantic models validate all inputs

See `docs/threat-model.md` for detailed security analysis.

## Development

```bash
# Run tests
pytest tests/

# Code formatting
black src/ tests/
ruff check src/ tests/

# Type checking
mypy src/
```

## Roadmap

- [ ] Streaming responses
- [ ] Conversation memory
- [ ] Document versioning
- [ ] Advanced analytics dashboard
- [ ] Kubernetes Helm charts
- [ ] Multi-tenant support

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - see LICENSE file for details.

---

Built with Python, FastAPI, LangChain, and Streamlit.
