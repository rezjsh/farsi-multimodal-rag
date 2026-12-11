"""Core data models shared by ingestion, indexing, retrieval and the API."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

ChunkKind = Literal["text", "table", "ocr", "image"]


def utcnow_iso() -> str:
    """Current UTC time as ISO string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class DocumentRecord(BaseModel):
    """Metadata about an ingested document."""

    document_id: str
    file_name: str
    file_type: str
    size_bytes: int = 0
    path: str = ""
    page_count: int = 0
    image_count: int = 0
    table_count: int = 0
    chunk_count: int = 0
    status: Literal["processing", "indexed", "failed"] = "processing"
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)  # non-fatal issues (e.g. OCR unavailable)
    uploaded_at: str = Field(default_factory=utcnow_iso)


class Chunk(BaseModel):
    """A retrievable unit: text passage, table, OCR text or image caption."""

    chunk_id: str
    document_id: str
    file_name: str
    page: int
    kind: ChunkKind = "text"
    text: str  # display text (ZWNJ preserved)
    index_text: str = ""  # text used for embedding / lexical matching
    image_id: str | None = None
    image_path: str | None = None


class ImageRecord(BaseModel):
    """An extracted figure or scanned page image."""

    image_id: str
    document_id: str
    file_name: str
    page: int
    path: str
    caption: str = ""
    ocr_text: str = ""
    width: int = 0
    height: int = 0


class RetrievedChunk(BaseModel):
    """Chunk with retrieval score."""

    chunk: Chunk
    score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0


class RetrievedImage(BaseModel):
    """Image with retrieval score."""

    image_id: str
    file_name: str
    page: int
    path: str
    caption: str = ""
    score: float = 0.0


class IngestionResult(BaseModel):
    """Everything produced by the ingestion pipeline for one file."""

    document: DocumentRecord
    chunks: list[Chunk] = Field(default_factory=list)
    images: list[ImageRecord] = Field(default_factory=list)
