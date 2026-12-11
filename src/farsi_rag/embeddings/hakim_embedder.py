"""MCINext/Hakim — primary Persian text embedder."""

from __future__ import annotations

from farsi_rag.embeddings.base import SentenceTransformerEmbedder


class HakimEmbedder(SentenceTransformerEmbedder):
    """Persian embedding model Hakim (loaded through sentence-transformers)."""

    def __init__(
        self,
        model_name: str = "MCINext/Hakim",
        batch_size: int = 8,
        trust_remote_code: bool = False,
    ) -> None:
        # Remote code is opt-in (EMBEDDING_TRUST_REMOTE_CODE); never enabled implicitly.
        super().__init__(model_name, trust_remote_code=trust_remote_code, batch_size=batch_size)
