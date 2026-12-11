"""RagEngine: single facade wiring ingestion, indexing, retrieval and generation.

Used by the FastAPI backend, the Streamlit local mode, scripts and evaluation.
Business logic lives here/in the packages below it — never in UI code.

Heavy components (embedding models, vector store, retriever) are created lazily, so
constructing the engine and calling :meth:`RagEngine.health` is cheap and never downloads or
loads a model. Call :meth:`RagEngine.warm_up` to load everything in the background.
"""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress

from farsi_rag.embeddings.base import ImageEmbedder, TextEmbedder
from farsi_rag.embeddings.factory import create_image_embedder, create_text_embedder
from farsi_rag.generation.generator import AnswerGenerator, RagAnswer
from farsi_rag.generation.groq_client import GroqClient
from farsi_rag.indexing.base import VectorStore
from farsi_rag.indexing.indexer import Indexer, create_vector_store, ping_vector_db
from farsi_rag.indexing.schemas import DocumentRecord
from farsi_rag.ingestion.metadata import DocumentRegistry, make_document_id
from farsi_rag.ingestion.persian_ocr import tesseract_status
from farsi_rag.ingestion.pipeline import IngestionPipeline, safe_file_name
from farsi_rag.logging import get_logger
from farsi_rag.observability.metrics import MetricsRecorder
from farsi_rag.retrieval.retriever import Retriever
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)
ProgressFn = Callable[[str, float], None]

_UNSET = object()  # "create the image embedder from settings" (None means "disabled")
_KEEP_ON_CLEAR = {".gitkeep", "feedback.jsonl", "query_log.jsonl"}


class RagEngine:
    """High-level application service. Dependencies can be injected for tests."""

    def __init__(
        self,
        settings: Settings | None = None,
        text_embedder: TextEmbedder | None = None,
        image_embedder: ImageEmbedder | None | object = _UNSET,
        store: VectorStore | None = None,
        llm: GroqClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._text_embedder = text_embedder
        self._image_embedder = image_embedder
        self._store = store
        self._indexer: Indexer | None = None
        self._retriever: Retriever | None = None
        self._generator: AnswerGenerator | None = None
        self._init_lock = threading.RLock()
        self.registry = DocumentRegistry(self.settings)
        self.pipeline = IngestionPipeline(self.settings)
        self.llm = llm or GroqClient(self.settings)
        self.metrics = MetricsRecorder(self.settings)

    # -- lazy components -------------------------------------------------
    @property
    def text_embedder(self) -> TextEmbedder:
        """Text embedder (loads the model on first use, with fallback)."""
        with self._init_lock:
            if self._text_embedder is None:
                self._text_embedder = create_text_embedder(self.settings)
            return self._text_embedder

    @property
    def image_embedder(self) -> ImageEmbedder | None:
        """CLIP embedder, or ``None`` when disabled/unavailable."""
        with self._init_lock:
            if self._image_embedder is _UNSET:
                self._image_embedder = create_image_embedder(self.settings)
            return self._image_embedder  # type: ignore[return-value]

    @property
    def store(self) -> VectorStore:
        """Vector store (collections are tagged with the active embedding model)."""
        with self._init_lock:
            if self._store is None:
                self._store = create_vector_store(self.settings, self.text_embedder.name)
            return self._store

    @property
    def indexer(self) -> Indexer:
        with self._init_lock:
            if self._indexer is None:
                self._indexer = Indexer(
                    self.store, self.text_embedder, self.image_embedder, self.settings
                )
            return self._indexer

    @property
    def retriever(self) -> Retriever:
        with self._init_lock:
            if self._retriever is None:
                self._retriever = Retriever(
                    self.store, self.text_embedder, self.image_embedder, self.settings
                )
            return self._retriever

    @property
    def generator(self) -> AnswerGenerator:
        with self._init_lock:
            if self._generator is None:
                self._generator = AnswerGenerator(self.retriever, self.llm, self.settings)
            return self._generator

    @property
    def ready(self) -> bool:
        """True once the embedding model and vector store are loaded."""
        return self._text_embedder is not None and self._store is not None

    def warm_up(self) -> None:
        """Load models and open the store (safe to call from a background thread)."""
        _ = self.retriever, self.indexer
        logger.info("engine ready (embedder=%s)", self.text_embedder.name)

    def _invalidate(self) -> None:
        if self._retriever is not None:
            self._retriever.invalidate()

    # -- documents ------------------------------------------------------
    def ingest(
        self, file_name: str, content: bytes, progress: ProgressFn | None = None
    ) -> DocumentRecord:
        """Save, parse, OCR, chunk, embed and index one uploaded file."""
        file_name = safe_file_name(file_name)
        for old in self.registry.find_by_name(file_name):  # re-upload replaces
            self.delete_document(old.document_id)
        path = self.pipeline.save_raw(file_name, content)
        doc_id = make_document_id(file_name, content)
        placeholder = DocumentRecord(
            document_id=doc_id, file_name=file_name, file_type=path.suffix.lstrip("."),
            size_bytes=len(content), path=self.settings.to_data_relative(path),
            status="processing",
        )  # fmt: skip
        self.registry.upsert(placeholder)
        try:
            _ = self.indexer  # fail fast on model/store problems, before the expensive OCR
            result = self.pipeline.process(path, file_name, progress)
            result.document.uploaded_at = placeholder.uploaded_at
            self.indexer.index(result, progress)
            result.document.status = "indexed"
            self.registry.upsert(result.document)
            self._invalidate()
            return result.document
        except Exception as exc:
            logger.exception("ingestion failed for %s", file_name)
            with suppress(Exception):  # never leave orphaned vectors behind
                self.indexer.delete_document(doc_id)
            placeholder.status = "failed"
            placeholder.error = str(exc)[:500]
            self.registry.upsert(placeholder)
            self._invalidate()
            raise

    def delete_document(self, document_id: str) -> bool:
        """Delete vectors, generated artifacts and the raw file of a document."""
        record = self.registry.get(document_id)
        if record is None:
            return False
        with suppress(Exception):  # a failed document may have no vectors / no store access
            self.indexer.delete_document(document_id)
        self.pipeline.remove_artifacts(record)
        self.registry.delete(document_id)
        self._invalidate()
        logger.info("deleted document %s (%s)", record.file_name, document_id)
        return True

    def list_documents(self) -> list[DocumentRecord]:
        """All registered documents."""
        return self.registry.list()

    # -- querying -------------------------------------------------------
    def query(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> RagAnswer:
        """Answer a Persian question with citations."""
        ans = self.generator.answer(question, document_ids, history)
        self.metrics.record_query(ans)
        return ans

    def query_stream(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[tuple[str, object]]:
        """Streaming variant: yields ("delta", text) then ("final", RagAnswer)."""
        for kind, payload in self.generator.stream(question, document_ids, history):
            if kind == "final":
                self.metrics.record_query(payload)  # type: ignore[arg-type]
            yield kind, payload

    # -- index management -------------------------------------------------
    def stats(self) -> dict[str, object]:
        """Counts and configuration for the status page."""
        s = self.store.stats()
        docs = self.registry.list()
        indexed = [d for d in docs if d.status == "indexed"]
        return {
            "documents": len(docs),
            "chunks": s["chunks"],
            # figures extracted from documents (image *vectors* exist only when CLIP is enabled)
            "images": sum(d.image_count for d in indexed) or s["images"],
            "vectors": s["vectors"],
            "embedding_model": self.text_embedder.name,
            "image_embedding_model": getattr(self.image_embedder, "name", None),
            "vector_db": self.store.name,
            # documents are registered but the active collection is empty -> model/store changed
            "needs_rebuild": bool(indexed) and s["chunks"] == 0,
        }

    def rebuild_index(self, progress: ProgressFn | None = None) -> int:
        """Re-embed all stored chunks (e.g. after changing the embedding model)."""
        n = self.indexer.rebuild(progress)
        self._invalidate()
        return n

    def clear_database(self) -> None:
        """Remove every vector, document record and generated artifact.

        Placeholder files (``.gitkeep``) and the feedback / query logs are preserved.
        """
        self.store.clear()
        self.registry.clear()
        s = self.settings
        for root in (s.raw_dir, s.interim_dir, s.processed_dir):
            if not root.exists():
                continue
            for child in root.iterdir():
                targets = list(child.iterdir()) if child.is_dir() else [child]
                for item in targets:
                    if item.name in _KEEP_ON_CLEAR:
                        continue
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
        self._invalidate()

    def health(self) -> dict[str, object]:
        """Component status for /api/health. Cheap: never loads a model."""
        ocr = tesseract_status(self.settings.ocr_language)
        reachable = ping_vector_db(self.settings, self._store)
        return {
            "status": "ok" if reachable else "degraded",
            "ready": self.ready,
            "vector_db": {"type": self.settings.vector_db, "reachable": reachable},
            "embedding_model": (
                self._text_embedder.name if self._text_embedder else self.settings.embedding_model
            ),
            "groq": {
                "configured": self.settings.groq_configured,
                "model": self.settings.groq_model,
            },
            "ocr": ocr,
        }
