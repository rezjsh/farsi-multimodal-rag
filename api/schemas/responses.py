"""Response models. Query responses reuse the core RagAnswer schema."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from farsi_rag.generation.generator import QueryResponse
from farsi_rag.indexing.schemas import DocumentRecord

__all__ = ["DocumentsResponse", "HealthResponse", "JobOut", "QueryResponse", "StatsResponse",
           "UploadResponse"]  # fmt: skip


class JobOut(BaseModel):
    """Background ingestion job status."""

    job_id: str
    file_name: str = ""
    status: str
    stage: str = ""
    progress: float = 0.0
    error: str | None = None
    result: dict[str, Any] = Field(default_factory=dict)


class UploadResponse(BaseModel):
    """Result of POST /api/documents/upload."""

    jobs: list[JobOut]
    rejected: list[dict[str, str]] = Field(default_factory=list)


class DocumentsResponse(BaseModel):
    """Result of GET /api/documents."""

    documents: list[DocumentRecord]


class StatsResponse(BaseModel):
    """Index statistics."""

    documents: int
    chunks: int
    images: int
    vectors: int
    embedding_model: str
    image_embedding_model: str | None = None
    vector_db: str
    needs_rebuild: bool = False


class HealthResponse(BaseModel):
    """Result of GET /api/health."""

    app: str = "farsi-multimodal-rag"
    status: str
    ready: bool = False
    vector_db: dict[str, Any]
    embedding_model: str
    groq: dict[str, Any]
    ocr: dict[str, Any] = Field(default_factory=dict)
