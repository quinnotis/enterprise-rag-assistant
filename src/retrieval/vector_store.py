"""
Vector store abstraction supporting FAISS and Chroma.
Provides unified interface for similarity search operations.
"""

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .embeddings import EmbeddingService, get_embedding_service
from ..core.config import VectorStoreType, get_settings


class SearchResult:
    """Represents a search result from vector store."""

    def __init__(
        self,
        content: str,
        metadata: dict,
        score: float,
        id: str,
    ):
        self.content = content
        self.metadata = metadata
        self.score = score
        self.id = id

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score,
        }


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add_texts(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """Add texts to the vector store."""
        pass

    @abstractmethod
    def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None,
    ) -> list[SearchResult]:
        """Search for similar documents."""
        pass

    @abstractmethod
    def delete(self, ids: list[str]) -> None:
        """Delete documents by ID."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the vector store to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load the vector store from disk."""
        pass

    @property
    @abstractmethod
    def count(self) -> int:
        """Return number of documents in store."""
        pass


class FAISSVectorStore(VectorStore):
    """
    FAISS-based vector store for high-performance similarity search.
    Ideal for large-scale deployments requiring fast retrieval.
    """

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        index_type: str = "Flat",
    ):
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss-cpu package required. Install with: pip install faiss-cpu"
            )

        self.faiss = faiss
        self.embedding_service = embedding_service or get_embedding_service()
        self.index_type = index_type

        # Initialize empty index
        self.dimension = self.embedding_service.dimensions
        self.index = self._create_index()

        # Metadata storage (FAISS doesn't store metadata natively)
        self._texts: list[str] = []
        self._metadatas: list[dict] = []
        self._ids: list[str] = []

    def _create_index(self):
        """Create FAISS index based on configuration."""
        if self.index_type == "Flat":
            return self.faiss.IndexFlatIP(self.dimension)  # Inner product for cosine
        elif self.index_type == "IVF":
            # IVF for larger datasets
            quantizer = self.faiss.IndexFlatIP(self.dimension)
            return self.faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        else:
            return self.faiss.IndexFlatIP(self.dimension)

    def add_texts(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """Add texts to the FAISS index."""
        if not texts:
            return []

        # Generate embeddings
        embeddings = self.embedding_service.embed_batch(texts)

        # Normalize for cosine similarity
        vectors = np.array(embeddings, dtype=np.float32)
        self.faiss.normalize_L2(vectors)

        # Generate IDs if not provided
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in texts]

        # Ensure metadatas list matches
        if metadatas is None:
            metadatas = [{} for _ in texts]

        # Add to index
        self.index.add(vectors)

        # Store metadata
        self._texts.extend(texts)
        self._metadatas.extend(metadatas)
        self._ids.extend(ids)

        return ids

    def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None,
    ) -> list[SearchResult]:
        """Search for similar documents."""
        if self.count == 0:
            return []

        # Embed query
        query_embedding = self.embedding_service.embed(query)
        query_vector = np.array([query_embedding], dtype=np.float32)
        self.faiss.normalize_L2(query_vector)

        # Search
        scores, indices = self.index.search(query_vector, min(k * 3, self.count))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue

            metadata = self._metadatas[idx]

            # Apply filter
            if filter:
                if not self._matches_filter(metadata, filter):
                    continue

            results.append(
                SearchResult(
                    content=self._texts[idx],
                    metadata=metadata,
                    score=float(score),
                    id=self._ids[idx],
                )
            )

            if len(results) >= k:
                break

        return results

    def _matches_filter(self, metadata: dict, filter: dict) -> bool:
        """Check if metadata matches filter criteria."""
        for key, value in filter.items():
            if key not in metadata:
                return False
            if isinstance(value, dict):
                if "$in" in value:
                    if metadata[key] not in value["$in"]:
                        return False
                elif "$eq" in value:
                    if metadata[key] != value["$eq"]:
                        return False
            else:
                if metadata[key] != value:
                    return False
        return True

    def delete(self, ids: list[str]) -> None:
        """Delete documents by ID (rebuilds index)."""
        # FAISS doesn't support deletion, so we rebuild
        indices_to_keep = [
            i for i, id_ in enumerate(self._ids) if id_ not in ids
        ]

        if len(indices_to_keep) == len(self._ids):
            return  # Nothing to delete

        self._texts = [self._texts[i] for i in indices_to_keep]
        self._metadatas = [self._metadatas[i] for i in indices_to_keep]
        self._ids = [self._ids[i] for i in indices_to_keep]

        # Rebuild index
        self.index = self._create_index()
        if self._texts:
            embeddings = self.embedding_service.embed_batch(self._texts)
            vectors = np.array(embeddings, dtype=np.float32)
            self.faiss.normalize_L2(vectors)
            self.index.add(vectors)

    def save(self, path: str) -> None:
        """Save index and metadata to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        self.faiss.write_index(self.index, str(path / "index.faiss"))

        # Save metadata
        metadata = {
            "texts": self._texts,
            "metadatas": self._metadatas,
            "ids": self._ids,
            "dimension": self.dimension,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f)

    def load(self, path: str) -> None:
        """Load index and metadata from disk."""
        path = Path(path)

        if not (path / "index.faiss").exists():
            return

        # Load FAISS index
        self.index = self.faiss.read_index(str(path / "index.faiss"))

        # Load metadata
        with open(path / "metadata.json", "r") as f:
            metadata = json.load(f)

        self._texts = metadata["texts"]
        self._metadatas = metadata["metadatas"]
        self._ids = metadata["ids"]
        self.dimension = metadata["dimension"]

    @property
    def count(self) -> int:
        return len(self._ids)


class ChromaVectorStore(VectorStore):
    """
    Chroma-based vector store with native metadata filtering.
    Excellent for development and medium-scale deployments.
    """

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        collection_name: str = "documents",
        persist_directory: Optional[str] = None,
    ):
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError:
            raise ImportError(
                "chromadb package required. Install with: pip install chromadb"
            )

        self.embedding_service = embedding_service or get_embedding_service()

        # Initialize Chroma client
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_texts(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """Add texts to Chroma collection."""
        if not texts:
            return []

        # Generate embeddings
        embeddings = self.embedding_service.embed_batch(texts)

        # Generate IDs if not provided
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in texts]

        # Clean metadatas (Chroma doesn't like None values)
        if metadatas:
            metadatas = [
                {k: v for k, v in m.items() if v is not None}
                for m in metadatas
            ]

        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )

        return ids

    def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None,
    ) -> list[SearchResult]:
        """Search Chroma collection."""
        query_embedding = self.embedding_service.embed(query)

        # Convert filter to Chroma format
        where = None
        if filter:
            where = self._convert_filter(filter)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, id_ in enumerate(results["ids"][0]):
                # Convert distance to similarity score
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # Cosine distance to similarity

                search_results.append(
                    SearchResult(
                        content=results["documents"][0][i],
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        score=score,
                        id=id_,
                    )
                )

        return search_results

    def _convert_filter(self, filter: dict) -> dict:
        """Convert our filter format to Chroma's where clause."""
        where = {}
        for key, value in filter.items():
            if isinstance(value, dict):
                if "$in" in value:
                    where[key] = {"$in": value["$in"]}
                elif "$eq" in value:
                    where[key] = {"$eq": value["$eq"]}
            else:
                where[key] = {"$eq": value}
        return where

    def delete(self, ids: list[str]) -> None:
        """Delete documents by ID."""
        self.collection.delete(ids=ids)

    def save(self, path: str) -> None:
        """Chroma with PersistentClient auto-saves."""
        pass

    def load(self, path: str) -> None:
        """Chroma with PersistentClient auto-loads."""
        pass

    @property
    def count(self) -> int:
        return self.collection.count()


def get_vector_store(
    embedding_service: Optional[EmbeddingService] = None,
    persist_path: Optional[str] = None,
) -> VectorStore:
    """
    Factory function to create configured vector store.

    Automatically selects FAISS or Chroma based on settings.
    """
    settings = get_settings()
    embedding_service = embedding_service or get_embedding_service()
    persist_path = persist_path or settings.vector_store_path

    if settings.vector_store_type == VectorStoreType.FAISS:
        store = FAISSVectorStore(embedding_service=embedding_service)
        if persist_path and Path(persist_path).exists():
            store.load(persist_path)
        return store
    elif settings.vector_store_type == VectorStoreType.CHROMA:
        return ChromaVectorStore(
            embedding_service=embedding_service,
            persist_directory=persist_path,
        )
    else:
        raise ValueError(f"Unsupported vector store type: {settings.vector_store_type}")
