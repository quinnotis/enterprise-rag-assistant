"""
Document loader supporting multiple file formats.
Handles PDFs, Markdown, CSV, and text files.
"""

import csv
import hashlib
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class Document(BaseModel):
    """Represents a loaded document with metadata."""

    id: str = Field(..., description="Unique document identifier")
    content: str = Field(..., description="Document text content")
    source: str = Field(..., description="Source file path or URL")
    doc_type: str = Field(..., description="Document type (pdf, md, csv, txt)")
    title: Optional[str] = Field(default=None, description="Document title")
    classification: str = Field(
        default="public", description="Security classification"
    )
    metadata: dict = Field(default_factory=dict, description="Additional metadata")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class BaseLoader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self, file_path: Path) -> Document:
        """Load a document from file."""
        pass

    @abstractmethod
    def supports(self, file_path: Path) -> bool:
        """Check if this loader supports the file type."""
        pass

    def _generate_id(self, file_path: Path, content: str) -> str:
        """Generate a unique ID based on file path and content hash."""
        hash_input = f"{file_path}:{content[:1000]}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]

    def _extract_title(self, file_path: Path, content: str) -> str:
        """Extract or generate document title."""
        # Try to extract from first heading
        lines = content.split("\n")
        for line in lines[:10]:
            if line.startswith("# "):
                return line[2:].strip()
        # Fall back to filename
        return file_path.stem.replace("_", " ").replace("-", " ").title()


class PDFLoader(BaseLoader):
    """Loader for PDF documents using PyMuPDF."""

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() == ".pdf"

    def load(self, file_path: Path) -> Document:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "PyMuPDF is required for PDF loading. Install with: pip install pymupdf"
            )

        doc = fitz.open(file_path)
        text_parts = []
        metadata = {
            "page_count": len(doc),
            "author": doc.metadata.get("author", ""),
            "title": doc.metadata.get("title", ""),
            "subject": doc.metadata.get("subject", ""),
        }

        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                text_parts.append(f"[Page {page_num + 1}]\n{text}")

        doc.close()

        content = "\n\n".join(text_parts)

        return Document(
            id=self._generate_id(file_path, content),
            content=content,
            source=str(file_path),
            doc_type="pdf",
            title=metadata.get("title") or self._extract_title(file_path, content),
            metadata=metadata,
        )


class MarkdownLoader(BaseLoader):
    """Loader for Markdown documents."""

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in [".md", ".markdown"]

    def load(self, file_path: Path) -> Document:
        content = file_path.read_text(encoding="utf-8")

        # Extract metadata from YAML frontmatter if present
        metadata = {}
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                try:
                    import yaml

                    metadata = yaml.safe_load(parts[1]) or {}
                    content = parts[2].strip()
                except Exception:
                    pass

        return Document(
            id=self._generate_id(file_path, content),
            content=content,
            source=str(file_path),
            doc_type="markdown",
            title=metadata.get("title") or self._extract_title(file_path, content),
            metadata=metadata,
        )


class CSVLoader(BaseLoader):
    """Loader for CSV documents - converts to readable text format."""

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() == ".csv"

    def load(self, file_path: Path) -> Document:
        rows = []
        with open(file_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []

            for i, row in enumerate(reader):
                # Convert each row to readable text
                row_text = f"Record {i + 1}:\n"
                row_text += "\n".join(
                    f"  {key}: {value}" for key, value in row.items() if value
                )
                rows.append(row_text)

        content = "\n\n".join(rows)

        return Document(
            id=self._generate_id(file_path, content),
            content=content,
            source=str(file_path),
            doc_type="csv",
            title=self._extract_title(file_path, content),
            metadata={
                "columns": headers,
                "row_count": len(rows),
            },
        )


class TextLoader(BaseLoader):
    """Loader for plain text documents."""

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in [".txt", ".text", ""]

    def load(self, file_path: Path) -> Document:
        content = file_path.read_text(encoding="utf-8")

        return Document(
            id=self._generate_id(file_path, content),
            content=content,
            source=str(file_path),
            doc_type="text",
            title=self._extract_title(file_path, content),
            metadata={},
        )


class DocumentLoader:
    """
    Unified document loader that automatically selects appropriate loader.

    Supports:
    - PDF files (.pdf)
    - Markdown files (.md, .markdown)
    - CSV files (.csv)
    - Text files (.txt)

    Example:
        loader = DocumentLoader()
        doc = loader.load("path/to/document.pdf")
        docs = loader.load_directory("path/to/docs/")
    """

    def __init__(self):
        self._loaders: list[BaseLoader] = [
            PDFLoader(),
            MarkdownLoader(),
            CSVLoader(),
            TextLoader(),
        ]

    def _get_loader(self, file_path: Path) -> Optional[BaseLoader]:
        """Get appropriate loader for file type."""
        for loader in self._loaders:
            if loader.supports(file_path):
                return loader
        return None

    def load(
        self,
        file_path: str | Path,
        classification: str = "public",
    ) -> Document:
        """
        Load a single document.

        Args:
            file_path: Path to the document
            classification: Security classification (public, internal, confidential)

        Returns:
            Loaded Document object
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        loader = self._get_loader(path)
        if not loader:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        doc = loader.load(path)
        doc.classification = classification

        return doc

    def load_directory(
        self,
        directory: str | Path,
        classification: str = "public",
        recursive: bool = True,
    ) -> list[Document]:
        """
        Load all supported documents from a directory.

        Args:
            directory: Path to directory
            classification: Default classification for loaded documents
            recursive: Whether to search subdirectories

        Returns:
            List of loaded Document objects
        """
        dir_path = Path(directory)

        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        documents = []
        pattern = "**/*" if recursive else "*"

        for file_path in dir_path.glob(pattern):
            if file_path.is_file() and self._get_loader(file_path):
                try:
                    doc = self.load(file_path, classification)
                    documents.append(doc)
                except Exception as e:
                    # Log error but continue with other files
                    print(f"Warning: Failed to load {file_path}: {e}")

        return documents

    def get_supported_extensions(self) -> list[str]:
        """Get list of supported file extensions."""
        return [".pdf", ".md", ".markdown", ".csv", ".txt", ".text"]
