"""Embedder interfaces and shared implementations."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import numpy as np

from farsi_rag.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class TextEmbedder(Protocol):
    """Interface for text embedders."""

    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    @property
    def dimension(self) -> int: ...


@runtime_checkable
class ImageEmbedder(Protocol):
    """Interface for image embedders (shared text/image space)."""

    name: str

    def embed_images(self, paths: list[str]) -> list[list[float]]: ...

    def embed_text(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Generic sentence-transformers embedder with lazy model loading."""

    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        doc_prefix: str = "",
        trust_remote_code: bool = False,
        batch_size: int = 16,
    ) -> None:
        self.name = model_name
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.trust_remote_code = trust_remote_code
        self.batch_size = batch_size
        self._model = None
        self._dim: int | None = None

    def _load(self):  # noqa: ANN202
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("loading embedding model %s", self.name)
            self._model = SentenceTransformer(self.name, trust_remote_code=self.trust_remote_code)
            self._dim = int(self._model.get_sentence_embedding_dimension() or 0)
        return self._model

    def load(self) -> None:
        """Force-load the model (raises if unavailable). Used for fallback detection."""
        self._load()

    @property
    def dimension(self) -> int:
        self._load()
        return int(self._dim or 0)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vecs = model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


class HashEmbedder:
    """Deterministic offline embedder (char n-gram hashing).

    Not semantically strong, but needs no model download. Used for tests, CI and
    smoke-running the app without network access (EMBEDDING_BACKEND=hash).
    """

    def __init__(self, dim: int = 512) -> None:
        self.name = f"hash-{dim}"
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self._dim, dtype=np.float32)
        t = re.sub(r"\s+", " ", text.strip())
        grams = [t[i : i + n] for n in (2, 3, 4) for i in range(max(0, len(t) - n + 1))]
        for g in grams:
            h = int(hashlib.md5(g.encode("utf-8"), usedforsecurity=False).hexdigest()[:8], 16)
            v[h % self._dim] += 1.0
        n = float(np.linalg.norm(v))
        return (v / n if n else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)
