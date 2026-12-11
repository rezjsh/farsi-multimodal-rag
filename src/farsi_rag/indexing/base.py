"""Vector store interface implemented by Chroma and Qdrant."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from farsi_rag.indexing.schemas import Chunk, ImageRecord


@runtime_checkable
class VectorStore(Protocol):
    """Common contract for vector databases."""

    name: str

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    def add_images(self, images: list[ImageRecord], embeddings: list[list[float]]) -> None: ...

    def query_chunks(
        self, embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        """Return (chunk, similarity in [0,1]) pairs, best first."""
        ...

    def query_images(
        self, embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[ImageRecord, float]]: ...

    def all_chunks(self) -> list[Chunk]: ...

    def delete_document(self, document_id: str) -> None: ...

    def stats(self) -> dict[str, int]: ...

    def clear(self) -> None: ...

    def ping(self) -> bool: ...


def chunk_to_meta(c: Chunk) -> dict[str, str | int]:
    """Flatten a Chunk into primitive metadata (without its text)."""
    return {
        "chunk_id": c.chunk_id,
        "document_id": c.document_id,
        "file_name": c.file_name,
        "page": c.page,
        "kind": c.kind,
        "index_text": c.index_text,
        "image_id": c.image_id or "",
        "image_path": c.image_path or "",
    }


def meta_to_chunk(text: str, m: dict) -> Chunk:
    """Rebuild a Chunk from stored text + metadata."""
    return Chunk(
        chunk_id=m["chunk_id"], document_id=m["document_id"], file_name=m["file_name"],
        page=int(m["page"]), kind=m["kind"], text=text, index_text=m.get("index_text", ""),
        image_id=m.get("image_id") or None, image_path=m.get("image_path") or None,
    )  # fmt: skip


def image_to_meta(i: ImageRecord) -> dict[str, str | int]:
    """Flatten an ImageRecord into primitive metadata."""
    return {
        "image_id": i.image_id, "document_id": i.document_id, "file_name": i.file_name,
        "page": i.page, "path": i.path, "ocr_text": i.ocr_text[:2000],
        "width": i.width, "height": i.height,
    }  # fmt: skip


def meta_to_image(caption: str, m: dict) -> ImageRecord:
    """Rebuild an ImageRecord."""
    return ImageRecord(
        image_id=m["image_id"], document_id=m["document_id"], file_name=m["file_name"],
        page=int(m["page"]), path=m["path"], caption=caption, ocr_text=m.get("ocr_text", ""),
        width=int(m.get("width", 0)), height=int(m.get("height", 0)),
    )  # fmt: skip
