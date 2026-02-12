"""
Embedding service with vendor-neutral abstraction.
Supports OpenAI, AWS Bedrock, and HuggingFace embeddings.
"""

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Optional

import numpy as np

from ..core.config import EmbeddingProvider, get_settings


class BaseEmbedding(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        pass

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        pass

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return embedding dimensions."""
        pass


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI embedding implementation."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self._dimensions = 1536  # Default for text-embedding-3-small

    def embed_text(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            input=text,
            model=self.model,
        )
        return response.data[0].embedding

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # OpenAI supports batch embedding
        response = self.client.embeddings.create(
            input=texts,
            model=self.model,
        )
        return [item.embedding for item in response.data]

    @property
    def dimensions(self) -> int:
        return self._dimensions


class BedrockEmbedding(BaseEmbedding):
    """AWS Bedrock embedding implementation using Titan."""

    def __init__(
        self,
        region: str = "us-east-1",
        model_id: str = "amazon.titan-embed-text-v1",
    ):
        try:
            import boto3
        except ImportError:
            raise ImportError("boto3 package required. Install with: pip install boto3")

        self.client = boto3.client(
            "bedrock-runtime",
            region_name=region,
        )
        self.model_id = model_id
        self._dimensions = 1536  # Titan embedding dimensions

    def embed_text(self, text: str) -> list[float]:
        import json

        body = json.dumps({"inputText": text})
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        result = json.loads(response["body"].read())
        return result["embedding"]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Bedrock doesn't support batch, so we embed one at a time
        return [self.embed_text(text) for text in texts]

    @property
    def dimensions(self) -> int:
        return self._dimensions


class HuggingFaceEmbedding(BaseEmbedding):
    """HuggingFace local embedding for cost-effective/offline use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers required. "
                "Install with: pip install sentence-transformers"
            )

        self.model = SentenceTransformer(model_name)
        self._dimensions = self.model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> list[float]:
        embedding = self.model.encode(text)
        return embedding.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    @property
    def dimensions(self) -> int:
        return self._dimensions


class EmbeddingService:
    """
    Unified embedding service with provider abstraction.

    Automatically selects provider based on configuration.
    Provides consistent interface regardless of backend.

    Example:
        service = EmbeddingService()
        embedding = service.embed("Hello world")
        embeddings = service.embed_batch(["Hello", "World"])
    """

    def __init__(
        self,
        provider: Optional[EmbeddingProvider] = None,
        model: Optional[str] = None,
    ):
        self.settings = get_settings()
        self.provider = provider or self.settings.embedding_provider
        self.model = model or self.settings.embedding_model
        self._embedding = self._initialize_provider()

    def _initialize_provider(self) -> BaseEmbedding:
        """Initialize the configured embedding provider."""
        if self.provider == EmbeddingProvider.OPENAI:
            if not self.settings.openai_api_key:
                raise ValueError("OpenAI API key required for OpenAI embeddings")
            return OpenAIEmbedding(
                api_key=self.settings.openai_api_key,
                model=self.model,
            )
        elif self.provider == EmbeddingProvider.BEDROCK:
            return BedrockEmbedding(
                region=self.settings.aws_region,
            )
        elif self.provider == EmbeddingProvider.HUGGINGFACE:
            return HuggingFaceEmbedding(model_name=self.model)
        else:
            raise ValueError(f"Unsupported embedding provider: {self.provider}")

    def embed(self, text: str) -> list[float]:
        """Generate embedding for single text."""
        return self._embedding.embed_text(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        return self._embedding.embed_texts(texts)

    @property
    def dimensions(self) -> int:
        """Get embedding dimensions."""
        return self._embedding.dimensions

    def similarity(self, embedding1: list[float], embedding2: list[float]) -> float:
        """Calculate cosine similarity between two embeddings."""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))


@lru_cache()
def get_embedding_service() -> EmbeddingService:
    """Get singleton embedding service instance."""
    return EmbeddingService()
