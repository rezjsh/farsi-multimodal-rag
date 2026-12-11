"""Shared fixtures: isolated settings and an offline engine (hash embedder, no Groq)."""

from __future__ import annotations

from pathlib import Path

import pytest

from farsi_rag.embeddings.base import HashEmbedder
from farsi_rag.engine import RagEngine
from farsi_rag.settings import Settings

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=str(tmp_path / "data"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        embedding_backend="hash",
        enable_image_embeddings=False,
        groq_api_key="",
    )  # type: ignore[call-arg]


@pytest.fixture
def engine(settings: Settings) -> RagEngine:
    return RagEngine(settings=settings, text_embedder=HashEmbedder(), image_embedder=None)


@pytest.fixture
def sample_pdf() -> Path:
    return FIXTURES / "sample_fa.pdf"


@pytest.fixture
def sample_image() -> Path:
    return FIXTURES / "sample_fa_image.png"
