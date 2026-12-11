"""Factory for embedders with automatic fallback (Hakim -> BGE-M3)."""

from __future__ import annotations

from functools import lru_cache

from farsi_rag.embeddings.base import HashEmbedder, ImageEmbedder, TextEmbedder
from farsi_rag.embeddings.bge_m3_embedder import BgeM3Embedder
from farsi_rag.embeddings.clip_image_embedder import ClipImageEmbedder
from farsi_rag.embeddings.hakim_embedder import HakimEmbedder
from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


def _build(model_name: str, trust_remote_code: bool = False) -> TextEmbedder:
    lowered = model_name.lower()
    if "hakim" in lowered:
        return HakimEmbedder(model_name, trust_remote_code=trust_remote_code)
    return BgeM3Embedder(model_name)


def create_text_embedder(settings: Settings | None = None) -> TextEmbedder:
    """Create the text embedder, falling back if the primary model cannot be loaded."""
    settings = settings or get_settings()
    if settings.embedding_backend == "hash":
        return HashEmbedder()
    primary = _build(settings.embedding_model, settings.embedding_trust_remote_code)
    try:
        primary.load()  # type: ignore[attr-defined]
        return primary
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "primary embedder %s failed (%s); falling back to %s",
            settings.embedding_model, exc, settings.fallback_embedding_model,
        )  # fmt: skip
    fallback = _build(settings.fallback_embedding_model, settings.embedding_trust_remote_code)
    fallback.load()  # type: ignore[attr-defined]
    return fallback


def create_image_embedder(settings: Settings | None = None) -> ImageEmbedder | None:
    """Create the CLIP embedder, or None when disabled/unavailable."""
    settings = settings or get_settings()
    if not settings.enable_image_embeddings or settings.embedding_backend == "hash":
        return None
    emb = ClipImageEmbedder(settings.image_embedding_model)
    try:
        emb.load()
        return emb
    except Exception as exc:  # noqa: BLE001
        logger.warning("CLIP unavailable (%s); image vectors disabled", exc)
        return None


@lru_cache
def get_text_embedder() -> TextEmbedder:
    """Process-wide cached text embedder."""
    return create_text_embedder()


@lru_cache
def get_image_embedder() -> ImageEmbedder | None:
    """Process-wide cached image embedder."""
    return create_image_embedder()
