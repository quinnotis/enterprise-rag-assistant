"""
End-to-end document ingestion pipeline.
Coordinates loading, chunking, and vector store indexing.
"""

from pathlib import Path
from typing import Optional
import time

from pydantic import BaseModel, Field

from .loader import DocumentLoader, Document
from .chunker import DocumentChunker, DocumentChunk, ChunkingStrategy
from ..core.config import get_settings
from ..core.logging import get_audit_logger


class IngestionResult(BaseModel):
    """Result of document ingestion."""

    document_id: str
    source: str
    chunks_created: int
    status: str
    error_message: Optional[str] = None
    processing_time_ms: float


class IngestionPipeline:
    """
    Complete document ingestion pipeline.

    Handles:
    1. Loading documents from files/directories
    2. Chunking with configurable strategies
    3. Generating embeddings
    4. Storing in vector database
    5. Audit logging

    Example:
        pipeline = IngestionPipeline(vector_store=store)
        results = pipeline.ingest_directory("./docs", classification="internal")
    """

    def __init__(
        self,
        vector_store,  # VectorStore instance
        chunking_strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        self.settings = get_settings()
        self.audit_logger = get_audit_logger()

        self.loader = DocumentLoader()
        self.chunker = DocumentChunker(
            strategy=chunking_strategy,
            chunk_size=chunk_size or self.settings.chunk_size,
            overlap=chunk_overlap or self.settings.chunk_overlap,
        )
        self.vector_store = vector_store

    def ingest_file(
        self,
        file_path: str | Path,
        classification: str = "public",
        user_id: Optional[str] = None,
    ) -> IngestionResult:
        """
        Ingest a single document.

        Args:
            file_path: Path to document
            classification: Security classification
            user_id: User performing the ingestion (for audit)

        Returns:
            IngestionResult with status and metrics
        """
        start_time = time.time()
        path = Path(file_path)

        try:
            # Load document
            document = self.loader.load(path, classification)

            # Chunk document
            chunks = self.chunker.chunk(document)

            # Add to vector store
            self._add_chunks_to_store(chunks)

            processing_time = (time.time() - start_time) * 1000

            # Log success
            if user_id:
                self.audit_logger.log_document_ingestion(
                    user_id=user_id,
                    document_path=str(path),
                    chunks_created=len(chunks),
                    status="success",
                )

            return IngestionResult(
                document_id=document.id,
                source=str(path),
                chunks_created=len(chunks),
                status="success",
                processing_time_ms=processing_time,
            )

        except Exception as e:
            processing_time = (time.time() - start_time) * 1000

            # Log failure
            if user_id:
                self.audit_logger.log_document_ingestion(
                    user_id=user_id,
                    document_path=str(path),
                    chunks_created=0,
                    status="error",
                    error_message=str(e),
                )

            return IngestionResult(
                document_id="",
                source=str(path),
                chunks_created=0,
                status="error",
                error_message=str(e),
                processing_time_ms=processing_time,
            )

    def ingest_directory(
        self,
        directory: str | Path,
        classification: str = "public",
        user_id: Optional[str] = None,
        recursive: bool = True,
    ) -> list[IngestionResult]:
        """
        Ingest all documents from a directory.

        Args:
            directory: Path to directory
            classification: Default classification for documents
            user_id: User performing the ingestion
            recursive: Whether to process subdirectories

        Returns:
            List of IngestionResult for each file
        """
        dir_path = Path(directory)

        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        results = []
        pattern = "**/*" if recursive else "*"

        supported_extensions = self.loader.get_supported_extensions()

        for file_path in dir_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                result = self.ingest_file(file_path, classification, user_id)
                results.append(result)

        return results

    def ingest_documents(
        self,
        documents: list[Document],
        user_id: Optional[str] = None,
    ) -> list[IngestionResult]:
        """
        Ingest pre-loaded documents.
        Useful when documents come from non-file sources.
        """
        results = []

        for document in documents:
            start_time = time.time()

            try:
                chunks = self.chunker.chunk(document)
                self._add_chunks_to_store(chunks)

                processing_time = (time.time() - start_time) * 1000

                if user_id:
                    self.audit_logger.log_document_ingestion(
                        user_id=user_id,
                        document_path=document.source,
                        chunks_created=len(chunks),
                        status="success",
                    )

                results.append(
                    IngestionResult(
                        document_id=document.id,
                        source=document.source,
                        chunks_created=len(chunks),
                        status="success",
                        processing_time_ms=processing_time,
                    )
                )

            except Exception as e:
                processing_time = (time.time() - start_time) * 1000

                if user_id:
                    self.audit_logger.log_document_ingestion(
                        user_id=user_id,
                        document_path=document.source,
                        chunks_created=0,
                        status="error",
                        error_message=str(e),
                    )

                results.append(
                    IngestionResult(
                        document_id=document.id,
                        source=document.source,
                        chunks_created=0,
                        status="error",
                        error_message=str(e),
                        processing_time_ms=processing_time,
                    )
                )

        return results

    def _add_chunks_to_store(self, chunks: list[DocumentChunk]) -> None:
        """Add chunks to vector store."""
        texts = [chunk.content for chunk in chunks]
        metadatas = [
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "source": chunk.source,
                "classification": chunk.classification,
                "chunk_index": chunk.chunk_index,
                **chunk.metadata,
            }
            for chunk in chunks
        ]
        ids = [chunk.id for chunk in chunks]

        self.vector_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def get_stats(self) -> dict:
        """Get ingestion pipeline statistics."""
        return {
            "vector_store_type": self.settings.vector_store_type.value,
            "chunk_size": self.chunker.chunk_size,
            "chunk_overlap": self.chunker.overlap,
            "chunking_strategy": self.chunker.strategy.value,
            "supported_formats": self.loader.get_supported_extensions(),
        }
