"""Chroma-backed vector store (local persistent, no Docker needed)."""

from __future__ import annotations

import re
from pathlib import Path

import chromadb

from farsi_rag.indexing.base import (
    chunk_to_meta,
    image_to_meta,
    meta_to_chunk,
    meta_to_image,
)
from farsi_rag.indexing.schemas import Chunk, ImageRecord
from farsi_rag.logging import get_logger

logger = get_logger(__name__)
_BATCH = 256


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()[:40]


class ChromaStore:
    """Two collections: text chunks (text-embedder space) and images (CLIP space)."""

    name = "chroma"

    def __init__(
        self,
        persist_dir: str | Path,
        prefix: str = "farsi_rag",
        model_tag: str = "",
        image_model_tag: str = "",
    ) -> None:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        tag = _slug(model_tag) or "default"
        self._text_name = f"{prefix}_text_{tag}"[:62]
        self._image_name = f"{prefix}_images_{_slug(image_model_tag) or 'default'}"[:62]
        self.text = self.client.get_or_create_collection(
            self._text_name, metadata={"hnsw:space": "cosine"}
        )
        self.images = self.client.get_or_create_collection(
            self._image_name, metadata={"hnsw:space": "cosine"}
        )

    # -- writes ---------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for i in range(0, len(chunks), _BATCH):
            part = chunks[i : i + _BATCH]
            self.text.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=embeddings[i : i + _BATCH],
                documents=[c.text for c in part],
                metadatas=[chunk_to_meta(c) for c in part],
            )

    def add_images(self, images: list[ImageRecord], embeddings: list[list[float]]) -> None:
        for i in range(0, len(images), _BATCH):
            part = images[i : i + _BATCH]
            self.images.upsert(
                ids=[im.image_id for im in part],
                embeddings=embeddings[i : i + _BATCH],
                documents=[im.caption or " " for im in part],
                metadatas=[image_to_meta(im) for im in part],
            )

    # -- reads ----------------------------------------------------------
    @staticmethod
    def _where(document_ids: list[str] | None) -> dict | None:
        if not document_ids:
            return None
        if len(document_ids) == 1:
            return {"document_id": document_ids[0]}
        return {"document_id": {"$in": document_ids}}

    def query_chunks(
        self, embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        n = self.text.count()
        if n == 0:
            return []
        res = self.text.query(
            query_embeddings=[embedding], n_results=min(top_k, n), where=self._where(document_ids)
        )
        out: list[tuple[Chunk, float]] = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            out.append((meta_to_chunk(doc, meta), max(0.0, 1.0 - float(dist))))
        return out

    def query_images(
        self, embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[ImageRecord, float]]:
        n = self.images.count()
        if n == 0:
            return []
        try:
            res = self.images.query(
                query_embeddings=[embedding], n_results=min(top_k, n),
                where=self._where(document_ids),
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - e.g. dimension mismatch
            logger.warning("image query failed: %s", exc)
            return []
        return [
            (meta_to_image(doc, meta), max(0.0, 1.0 - float(dist)))
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]

    def all_chunks(self) -> list[Chunk]:
        n = self.text.count()
        if n == 0:
            return []
        res = self.text.get(include=["documents", "metadatas"], limit=n)
        return [
            meta_to_chunk(d, m) for d, m in zip(res["documents"], res["metadatas"], strict=True)
        ]

    def all_images(self) -> list[ImageRecord]:
        n = self.images.count()
        if n == 0:
            return []
        res = self.images.get(include=["documents", "metadatas"], limit=n)
        return [
            meta_to_image(d, m) for d, m in zip(res["documents"], res["metadatas"], strict=True)
        ]

    # -- maintenance ----------------------------------------------------
    def delete_document(self, document_id: str) -> None:
        self.text.delete(where={"document_id": document_id})
        self.images.delete(where={"document_id": document_id})

    def stats(self) -> dict[str, int]:
        chunks = self.text.count()
        images = self.images.count()
        return {"chunks": chunks, "images": images, "vectors": chunks + images}

    def clear(self) -> None:
        for name in (self._text_name, self._image_name):
            try:
                self.client.delete_collection(name)
            except Exception:  # noqa: BLE001
                pass
        self.text = self.client.get_or_create_collection(
            self._text_name, metadata={"hnsw:space": "cosine"}
        )
        self.images = self.client.get_or_create_collection(
            self._image_name, metadata={"hnsw:space": "cosine"}
        )

    def ping(self) -> bool:
        try:
            self.client.heartbeat()
            return True
        except Exception:  # noqa: BLE001
            return False
