"""Qdrant-backed vector store implementing the same interface as ChromaStore."""

from __future__ import annotations

import re
import uuid

from qdrant_client import QdrantClient, models

from farsi_rag.indexing.base import (
    chunk_to_meta,
    image_to_meta,
    meta_to_chunk,
    meta_to_image,
)
from farsi_rag.indexing.schemas import Chunk, ImageRecord
from farsi_rag.logging import get_logger

logger = get_logger(__name__)
_NS = uuid.UUID("6f1c1f0e-0a3b-4c8e-9a52-5b1d7a0e2f11")


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()[:40]


def _pid(key: str) -> str:
    return str(uuid.uuid5(_NS, key))


class QdrantStore:
    """Qdrant (server URL, local path, or ``:memory:``) with text and image collections."""

    name = "qdrant"

    def __init__(
        self,
        url: str = "http://localhost:6333",
        prefix: str = "farsi_rag",
        model_tag: str = "",
        image_model_tag: str = "",
    ) -> None:
        if url == ":memory:" or url.startswith(("/", ".")):
            self.client = (
                QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(path=url)
            )
        else:
            self.client = QdrantClient(url=url)
        tag = _slug(model_tag) or "default"
        self._text_name = f"{prefix}_text_{tag}"
        self._image_name = f"{prefix}_images_{_slug(image_model_tag) or 'default'}"
        self._local = url == ":memory:" or url.startswith(("/", "."))

    # -- helpers --------------------------------------------------------
    def _ensure(self, name: str, dim: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            self.client.create_collection(
                name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
            )
            if not self._local:  # payload indexes are a no-op (and warn) in local mode
                self.client.create_payload_index(
                    name, "document_id", models.PayloadSchemaType.KEYWORD
                )

    def _exists(self, name: str) -> bool:
        return name in {c.name for c in self.client.get_collections().collections}

    @staticmethod
    def _filter(document_ids: list[str] | None) -> models.Filter | None:
        if not document_ids:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))]
        )

    # -- writes ---------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._ensure(self._text_name, len(embeddings[0]))
        points = [
            models.PointStruct(
                id=_pid(c.chunk_id), vector=e, payload={**chunk_to_meta(c), "text": c.text}
            )
            for c, e in zip(chunks, embeddings, strict=True)
        ]
        self.client.upsert(self._text_name, points=points)

    def add_images(self, images: list[ImageRecord], embeddings: list[list[float]]) -> None:
        if not images:
            return
        self._ensure(self._image_name, len(embeddings[0]))
        points = [
            models.PointStruct(
                id=_pid(i.image_id), vector=e, payload={**image_to_meta(i), "caption": i.caption}
            )
            for i, e in zip(images, embeddings, strict=True)
        ]
        self.client.upsert(self._image_name, points=points)

    # -- reads ----------------------------------------------------------
    def query_chunks(
        self, embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        if not self._exists(self._text_name):
            return []
        res = self.client.query_points(
            self._text_name, query=embedding, limit=top_k,
            query_filter=self._filter(document_ids), with_payload=True,
        )  # fmt: skip
        return [
            (meta_to_chunk((p.payload or {})["text"], p.payload or {}), max(0.0, float(p.score)))
            for p in res.points
        ]

    def query_images(
        self, embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[ImageRecord, float]]:
        if not self._exists(self._image_name):
            return []
        try:
            res = self.client.query_points(
                self._image_name, query=embedding, limit=top_k,
                query_filter=self._filter(document_ids), with_payload=True,
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            logger.warning("image query failed: %s", exc)
            return []
        return [
            (
                meta_to_image((p.payload or {}).get("caption", ""), p.payload or {}),
                max(0.0, float(p.score)),
            )
            for p in res.points
        ]

    def all_chunks(self) -> list[Chunk]:
        if not self._exists(self._text_name):
            return []
        out: list[Chunk] = []
        offset = None
        while True:
            pts, offset = self.client.scroll(
                self._text_name, limit=256, offset=offset, with_payload=True
            )
            out += [meta_to_chunk((p.payload or {})["text"], p.payload or {}) for p in pts]
            if offset is None:
                break
        return out

    # -- maintenance ----------------------------------------------------
    def delete_document(self, document_id: str) -> None:
        flt = self._filter([document_id])
        for name in (self._text_name, self._image_name):
            if self._exists(name):
                self.client.delete(name, points_selector=models.FilterSelector(filter=flt))

    def stats(self) -> dict[str, int]:
        def count(name: str) -> int:
            return self.client.count(name, exact=True).count if self._exists(name) else 0

        chunks, images = count(self._text_name), count(self._image_name)
        return {"chunks": chunks, "images": images, "vectors": chunks + images}

    def clear(self) -> None:
        for name in (self._text_name, self._image_name):
            if self._exists(name):
                self.client.delete_collection(name)

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            return False
