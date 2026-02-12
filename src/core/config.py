"""
Configuration management using Pydantic Settings.
Supports environment variables and .env files for secure credential handling.
"""

from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    """Supported LLM providers - abstracted for vendor neutrality."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"
    LOCAL = "local"  # For testing with local models


class EmbeddingProvider(str, Enum):
    """Supported embedding providers."""
    OPENAI = "openai"
    BEDROCK = "bedrock"
    HUGGINGFACE = "huggingface"


class VectorStoreType(str, Enum):
    """Supported vector store backends."""
    FAISS = "faiss"
    CHROMA = "chroma"


class Settings(BaseSettings):
    """
    Application settings with environment variable support.

    All sensitive credentials should be set via environment variables
    or a .env file, never hardcoded.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Settings
    app_name: str = "Enterprise RAG Assistant"
    app_version: str = "1.0.0"
    debug: bool = Field(default=False, description="Enable debug mode")

    # LLM Configuration (Vendor-Neutral)
    llm_provider: LLMProvider = Field(
        default=LLMProvider.OPENAI,
        description="LLM provider: openai, bedrock, or local"
    )
    llm_model: str = Field(
        default="gpt-4-turbo-preview",
        description="Model identifier for the selected provider"
    )
    llm_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Temperature for LLM responses"
    )
    llm_max_tokens: int = Field(
        default=2048,
        description="Maximum tokens in LLM response"
    )

    # OpenAI Settings
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key (required if using OpenAI provider)"
    )

    # Anthropic Settings
    anthropic_api_key: Optional[str] = Field(
        default=None,
        description="Anthropic API key (required if using Anthropic provider)"
    )
    anthropic_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Anthropic model identifier"
    )

    # AWS Bedrock Settings
    aws_region: str = Field(
        default="us-east-1",
        description="AWS region for Bedrock"
    )
    aws_access_key_id: Optional[str] = Field(
        default=None,
        description="AWS access key (or use IAM role)"
    )
    aws_secret_access_key: Optional[str] = Field(
        default=None,
        description="AWS secret key (or use IAM role)"
    )
    bedrock_model_id: str = Field(
        default="anthropic.claude-3-sonnet-20240229-v1:0",
        description="Bedrock model ID"
    )

    # Embedding Configuration
    embedding_provider: EmbeddingProvider = Field(
        default=EmbeddingProvider.OPENAI,
        description="Embedding provider"
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model identifier"
    )
    embedding_dimensions: int = Field(
        default=1536,
        description="Embedding vector dimensions"
    )

    # Vector Store Configuration
    vector_store_type: VectorStoreType = Field(
        default=VectorStoreType.FAISS,
        description="Vector store backend"
    )
    vector_store_path: str = Field(
        default="./data/vector_store",
        description="Path for persisting vector store"
    )

    # Document Processing
    chunk_size: int = Field(
        default=1000,
        description="Document chunk size in characters"
    )
    chunk_overlap: int = Field(
        default=200,
        description="Overlap between chunks"
    )
    max_documents: int = Field(
        default=1000,
        description="Maximum documents to process"
    )

    # Retrieval Settings
    retrieval_top_k: int = Field(
        default=5,
        description="Number of documents to retrieve"
    )
    similarity_threshold: float = Field(
        default=0.3,
        description="Minimum similarity score for retrieval"
    )

    # API Settings
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_workers: int = Field(default=4, description="Number of API workers")

    # Audit Logging
    audit_log_path: str = Field(
        default="./logs/audit.jsonl",
        description="Path for audit log file"
    )
    enable_audit_logging: bool = Field(
        default=True,
        description="Enable audit logging"
    )

    # Role-Based Access Control
    enable_rbac: bool = Field(
        default=True,
        description="Enable role-based access control"
    )
    default_role: str = Field(
        default="student",
        description="Default role for unauthenticated users"
    )

    def get_llm_config(self) -> dict:
        """Get provider-specific LLM configuration."""
        base_config = {
            "temperature": self.llm_temperature,
            "max_tokens": self.llm_max_tokens,
        }

        if self.llm_provider == LLMProvider.OPENAI:
            return {
                **base_config,
                "model": self.llm_model,
                "api_key": self.openai_api_key,
            }
        elif self.llm_provider == LLMProvider.ANTHROPIC:
            return {
                **base_config,
                "model": self.anthropic_model,
                "api_key": self.anthropic_api_key,
            }
        elif self.llm_provider == LLMProvider.BEDROCK:
            return {
                **base_config,
                "model_id": self.bedrock_model_id,
                "region": self.aws_region,
            }
        else:
            return base_config


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Uses lru_cache to ensure single instance across application.
    """
    return Settings()
