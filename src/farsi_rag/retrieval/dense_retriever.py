"""Dense (embedding) retrieval over the text collection."""

from __future__ import annotations

from farsi_rag.embeddings.base import TextEmbedder
from farsi_rag.indexing.base import VectorStore
from farsi_rag.indexing.schemas import RetrievedChunk
from farsi_rag.retrieval.query_processor import ProcessedQuery


class DenseRetriever:
    """Embeds the query and queries the vector store."""

    def __init__(self, store: VectorStore, embedder: TextEmbedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(
        self, query: ProcessedQuery, top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievedChunk]:
        """Return the top-k chunks by cosine similarity."""
        vec = self.embedder.embed_query(query.index or query.display)
        hits = self.store.query_chunks(vec, top_k, document_ids)
        return [RetrievedChunk(chunk=c, score=s, dense_score=s) for c, s in hits]
