"""High-level multimodal retriever (text + tables + images)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from farsi_rag.embeddings.base import ImageEmbedder, TextEmbedder
from farsi_rag.indexing.base import VectorStore
from farsi_rag.indexing.schemas import RetrievedChunk, RetrievedImage
from farsi_rag.logging import get_logger
from farsi_rag.retrieval.dense_retriever import DenseRetriever
from farsi_rag.retrieval.filters import dedupe
from farsi_rag.retrieval.hybrid_retriever import HybridRetriever
from farsi_rag.retrieval.query_processor import ProcessedQuery, process_query
from farsi_rag.retrieval.reranker import Reranker
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


class RetrievalResult(BaseModel):
    """Output of the retriever."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)  # ranked, length <= top_k
    images: list[RetrievedImage] = Field(default_factory=list)


class Retriever:
    """Hybrid dense+lexical retrieval, reranking and image lookup."""

    def __init__(
        self,
        store: VectorStore,
        text_embedder: TextEmbedder,
        image_embedder: ImageEmbedder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store
        self.image_embedder = image_embedder
        self.dense = DenseRetriever(store, text_embedder)
        self.hybrid = HybridRetriever(store, self.dense, self.settings.hybrid_alpha)
        self.reranker = Reranker()

    def invalidate(self) -> None:
        """Reset caches after index changes."""
        self.hybrid.invalidate()

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
        with_images: bool = True,
    ) -> RetrievalResult:
        """Retrieve ranked chunks and related images for a Persian question."""
        top_k = top_k or self.settings.top_k
        pq = process_query(question)
        hits = self.hybrid.retrieve(pq, top_k, document_ids)
        hits = dedupe(self.reranker.rerank(pq, hits))[:top_k]
        images = self._images(pq, hits, document_ids) if with_images else []
        logger.info(
            "retrieved %d chunks, %d images for query %r", len(hits), len(images), pq.display[:60]
        )
        return RetrievalResult(query=pq.display, chunks=hits, images=images)

    # -- images ---------------------------------------------------------
    def _images(
        self, pq: ProcessedQuery, hits: list[RetrievedChunk], document_ids: list[str] | None
    ) -> list[RetrievedImage]:
        found: dict[str, RetrievedImage] = {}
        for h in hits[: self.settings.rerank_top_k + 2]:
            c = h.chunk
            path = c.image_path or self._scan_image_path(c.document_id, c.page, c.kind)
            if path and self.settings.from_data_relative(path).exists():
                image_id = c.image_id or f"{c.file_name}::page_{c.page}::scan"
                found.setdefault(
                    image_id,
                    RetrievedImage(
                        image_id=image_id, file_name=c.file_name, page=c.page, path=path,
                        caption=c.text[:200] if c.kind == "image" else "", score=h.score,
                    ),
                )  # fmt: skip
        if self.image_embedder is not None:
            try:
                vec = self.image_embedder.embed_text(pq.index or pq.display)
                for rec, score in self.store.query_images(
                    vec, self.settings.image_top_k, document_ids
                ):
                    if self.settings.from_data_relative(rec.path).exists():
                        found.setdefault(
                            rec.image_id,
                            RetrievedImage(
                                image_id=rec.image_id, file_name=rec.file_name, page=rec.page,
                                path=rec.path, caption=rec.caption, score=score,
                            ),
                        )  # fmt: skip
            except Exception as exc:  # noqa: BLE001
                logger.warning("image retrieval failed: %s", exc)
        return sorted(found.values(), key=lambda i: i.score, reverse=True)[
            : self.settings.image_top_k
        ]

    def _scan_image_path(self, document_id: str, page: int, kind: str) -> str | None:
        if kind != "ocr":
            return None
        base = self.settings.interim_dir
        for p in (
            base / "ocr" / document_id / f"page_{page}.png",
            base / "images" / document_id / f"page_{page}_figure_1.png",
        ):
            if p.exists():
                return self.settings.to_data_relative(p)
        return None
