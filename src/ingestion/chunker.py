"""
Document chunking with multiple strategies for optimal retrieval.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from .loader import Document


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""

    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"
    SENTENCE = "sentence"


class DocumentChunk(BaseModel):
    """Represents a chunk of a document."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str = Field(..., description="Chunk text content")
    document_id: str = Field(..., description="Parent document ID")
    chunk_index: int = Field(..., description="Chunk position in document")
    start_char: int = Field(..., description="Start character position")
    end_char: int = Field(..., description="End character position")

    # Inherited from parent document
    source: str = Field(..., description="Source file path")
    classification: str = Field(default="public", description="Security classification")

    # Chunk-specific metadata
    metadata: dict = Field(default_factory=dict)

    @property
    def char_count(self) -> int:
        """Number of characters in chunk."""
        return len(self.content)


class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""

    @abstractmethod
    def chunk(self, document: Document) -> list[DocumentChunk]:
        """Split document into chunks."""
        pass


class FixedSizeChunker(BaseChunker):
    """
    Fixed-size chunking with overlap.
    Simple and predictable, good for uniform content.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[DocumentChunk]:
        text = document.content
        chunks = []

        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence-ending punctuation
                for punct in [". ", ".\n", "! ", "!\n", "? ", "?\n"]:
                    last_punct = text[start:end].rfind(punct)
                    if last_punct != -1 and last_punct > self.chunk_size // 2:
                        end = start + last_punct + 1
                        break

            chunk_content = text[start:end].strip()

            if chunk_content:
                chunks.append(
                    DocumentChunk(
                        content=chunk_content,
                        document_id=document.id,
                        chunk_index=chunk_index,
                        start_char=start,
                        end_char=end,
                        source=document.source,
                        classification=document.classification,
                        metadata={
                            "doc_title": document.title,
                            "doc_type": document.doc_type,
                            **document.metadata,
                        },
                    )
                )
                chunk_index += 1

            start = end - self.overlap
            if start >= len(text) - self.overlap:
                break

        return chunks


class RecursiveChunker(BaseChunker):
    """
    Recursive chunking that respects document structure.
    Splits on headers, paragraphs, sentences, then characters.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 200,
        separators: Optional[list[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or [
            "\n\n\n",  # Multiple newlines (section breaks)
            "\n\n",  # Paragraph breaks
            "\n",  # Line breaks
            ". ",  # Sentences
            ", ",  # Clauses
            " ",  # Words
            "",  # Characters
        ]

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using separators."""
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator:
            splits = text.split(separator)
        else:
            # Character-level split
            splits = list(text)

        # Rejoin small chunks
        result = []
        current = ""

        for split in splits:
            test_chunk = current + (separator if current else "") + split

            if len(test_chunk) <= self.chunk_size:
                current = test_chunk
            else:
                if current:
                    result.append(current)

                if len(split) > self.chunk_size and remaining_separators:
                    # Recursively split with finer separator
                    result.extend(self._split_text(split, remaining_separators))
                else:
                    current = split

        if current:
            result.append(current)

        return result

    def chunk(self, document: Document) -> list[DocumentChunk]:
        splits = self._split_text(document.content, self.separators)
        chunks = []

        current_pos = 0
        for idx, content in enumerate(splits):
            content = content.strip()
            if not content:
                continue

            start_char = document.content.find(content, current_pos)
            if start_char == -1:
                start_char = current_pos
            end_char = start_char + len(content)
            current_pos = end_char

            chunks.append(
                DocumentChunk(
                    content=content,
                    document_id=document.id,
                    chunk_index=idx,
                    start_char=start_char,
                    end_char=end_char,
                    source=document.source,
                    classification=document.classification,
                    metadata={
                        "doc_title": document.title,
                        "doc_type": document.doc_type,
                        **document.metadata,
                    },
                )
            )

        return chunks


class SentenceChunker(BaseChunker):
    """
    Sentence-based chunking that groups sentences to target size.
    Best for narrative text where sentence boundaries matter.
    """

    def __init__(self, chunk_size: int = 1000, overlap_sentences: int = 2):
        self.chunk_size = chunk_size
        self.overlap_sentences = overlap_sentences

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        import re

        # Split on sentence-ending punctuation
        sentence_pattern = r"(?<=[.!?])\s+"
        sentences = re.split(sentence_pattern, text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, document: Document) -> list[DocumentChunk]:
        sentences = self._split_sentences(document.content)
        chunks = []

        current_sentences = []
        current_length = 0
        chunk_index = 0

        for sentence in sentences:
            if current_length + len(sentence) > self.chunk_size and current_sentences:
                # Create chunk from current sentences
                chunk_content = " ".join(current_sentences)
                start_char = document.content.find(current_sentences[0])
                end_char = document.content.find(
                    current_sentences[-1]
                ) + len(current_sentences[-1])

                chunks.append(
                    DocumentChunk(
                        content=chunk_content,
                        document_id=document.id,
                        chunk_index=chunk_index,
                        start_char=max(0, start_char),
                        end_char=min(len(document.content), end_char),
                        source=document.source,
                        classification=document.classification,
                        metadata={
                            "doc_title": document.title,
                            "doc_type": document.doc_type,
                            "sentence_count": len(current_sentences),
                            **document.metadata,
                        },
                    )
                )
                chunk_index += 1

                # Keep overlap sentences
                current_sentences = current_sentences[-self.overlap_sentences :]
                current_length = sum(len(s) for s in current_sentences)

            current_sentences.append(sentence)
            current_length += len(sentence)

        # Don't forget the last chunk
        if current_sentences:
            chunk_content = " ".join(current_sentences)
            start_char = document.content.find(current_sentences[0])

            chunks.append(
                DocumentChunk(
                    content=chunk_content,
                    document_id=document.id,
                    chunk_index=chunk_index,
                    start_char=max(0, start_char),
                    end_char=len(document.content),
                    source=document.source,
                    classification=document.classification,
                    metadata={
                        "doc_title": document.title,
                        "doc_type": document.doc_type,
                        "sentence_count": len(current_sentences),
                        **document.metadata,
                    },
                )
            )

        return chunks


class DocumentChunker:
    """
    Unified document chunker with strategy selection.

    Example:
        chunker = DocumentChunker(strategy=ChunkingStrategy.RECURSIVE)
        chunks = chunker.chunk(document)
    """

    def __init__(
        self,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = 1000,
        overlap: int = 200,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._chunker = self._get_chunker()

    def _get_chunker(self) -> BaseChunker:
        """Get chunker based on strategy."""
        if self.strategy == ChunkingStrategy.FIXED_SIZE:
            return FixedSizeChunker(self.chunk_size, self.overlap)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveChunker(self.chunk_size, self.overlap)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return SentenceChunker(self.chunk_size, self.overlap // 100)
        else:
            return RecursiveChunker(self.chunk_size, self.overlap)

    def chunk(self, document: Document) -> list[DocumentChunk]:
        """Split document into chunks using configured strategy."""
        return self._chunker.chunk(document)

    def chunk_many(self, documents: list[Document]) -> list[DocumentChunk]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk(doc))
        return all_chunks
