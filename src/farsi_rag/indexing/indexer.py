"""Indexer: embeds ingestion results and writes them to a vector store."""

from __future__ import annotations

import json
from collections.abc import Callable

from farsi_rag.embeddings.base import ImageEmbedder, TextEmbedder
from farsi_rag.indexing.base import VectorStore
from farsi_rag.indexing.chroma_store import ChromaStore
from farsi_rag.indexing.qdrant_store import QdrantStore
from farsi_rag.indexing.schemas import Chunk, ImageRecord, IngestionResult
from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)
ProgressFn = Callable[[str, float], None]
_EMBED_BATCH = 32


def create_vector_store(settings: Settings | None = None, model_tag: str = "") -> VectorStore:
    """Build the configured vector store (chroma by default)."""
    settings = settings or get_settings()
    if settings.vector_db == "qdrant":
        return QdrantStore(
            settings.qdrant_url,
            settings.collection_prefix,
            model_tag,
            settings.image_embedding_model,
        )
    return ChromaStore(
        settings.resolve(settings.chroma_persist_dir),
        settings.collection_prefix,
        model_tag,
        settings.image_embedding_model,
    )


def ping_vector_db(settings: Settings, store: VectorStore | None = None) -> bool:
    """Reachability check that does not require loading any model."""
    if store is not None:
        return store.ping()
    try:
        if settings.vector_db == "qdrant":
            from qdrant_client import QdrantClient

            if settings.qdrant_url == ":memory:" or settings.qdrant_url.startswith(("/", ".")):
                return True
            QdrantClient(url=settings.qdrant_url, timeout=2).get_collections()
            return True
        path = settings.resolve(settings.chroma_persist_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path.is_dir()
    except Exception:  # noqa: BLE001
        return False


class Indexer:
    """Embeds chunks and images, then stores them."""

    def __init__(
        self,
        store: VectorStore,
        text_embedder: TextEmbedder,
        image_embedder: ImageEmbedder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.settings = settings or get_settings()

    def index(self, result: IngestionResult, progress: ProgressFn | None = None) -> None:
        """Embed and store all chunks/images of one ingestion result."""
        self.index_parts(result.chunks, result.images, progress)

    def index_parts(
        self, chunks: list[Chunk], images: list[ImageRecord], progress: ProgressFn | None = None
    ) -> None:
        """Embed and store chunks and images."""
        vectors: list[list[float]] = []
        texts = [c.index_text or c.text for c in chunks]
        for i in range(0, len(texts), _EMBED_BATCH):
            vectors += self.text_embedder.embed_documents(texts[i : i + _EMBED_BATCH])
            if progress:
                progress("embedding", min(1.0, (i + _EMBED_BATCH) / max(1, len(texts))))
        if chunks:
            self.store.add_chunks(chunks, vectors)
        if progress:
            progress("indexing", 0.5)

        if images and self.image_embedder is not None:
            try:
                paths = [str(self.settings.from_data_relative(im.path)) for im in images]
                img_vecs = self.image_embedder.embed_images(paths)
                self.store.add_images(images, img_vecs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("image embedding failed, continuing without image vectors: %s", exc)
        if progress:
            progress("indexing", 1.0)
        logger.info("indexed %d chunks, %d images", len(chunks), len(images))

    def delete_document(self, document_id: str) -> None:
        """Remove all vectors of a document."""
        self.store.delete_document(document_id)

    def rebuild(self, progress: ProgressFn | None = None) -> int:
        """Re-embed everything from data/processed/chunks/*.json. Returns chunk count."""
        self.store.clear()
        total = 0
        files = sorted((self.settings.processed_dir / "chunks").glob("*.json"))
        for n, f in enumerate(files, start=1):
            try:
                payload = json.loads(f.read_text(encoding="utf-8"))
                chunks = [Chunk(**c) for c in payload["chunks"]]
                images = [ImageRecord(**i) for i in payload["images"]]
                self.index_parts(chunks, images)
                total += len(chunks)
            except Exception:  # noqa: BLE001 - one bad file must not abort the whole rebuild
                logger.exception("rebuild: skipped %s", f.name)
            if progress:
                progress("rebuild", n / max(1, len(files)))
        return total
