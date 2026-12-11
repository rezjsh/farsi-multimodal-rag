"""BAAI/bge-m3 — multilingual fallback text embedder."""

from __future__ import annotations

from farsi_rag.embeddings.base import SentenceTransformerEmbedder


class BgeM3Embedder(SentenceTransformerEmbedder):
    """BGE-M3 dense embedder (supports Persian)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 8) -> None:
        super().__init__(model_name, batch_size=batch_size)
