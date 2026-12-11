"""Hybrid retrieval: dense similarity fused with BM25 lexical scores."""

from __future__ import annotations

import math
from collections import Counter

from farsi_rag.indexing.base import VectorStore
from farsi_rag.indexing.schemas import Chunk, RetrievedChunk
from farsi_rag.ingestion.persian_normalizer import tokenize
from farsi_rag.retrieval.dense_retriever import DenseRetriever
from farsi_rag.retrieval.query_processor import ProcessedQuery


class BM25Index:
    """Minimal BM25 over index-normalized chunk text."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks = chunks
        self.docs = [tokenize(c.index_text or c.text) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        """BM25 score of every chunk for the query tokens."""
        out = []
        for tf, doc in zip(self.tf, self.docs, strict=True):
            dl = len(doc) or 1
            s = 0.0
            for t in query_tokens:
                f = tf.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out


class HybridRetriever:
    """Fuses dense and BM25 candidates: score = alpha*dense + (1-alpha)*bm25_norm."""

    def __init__(self, store: VectorStore, dense: DenseRetriever, alpha: float = 0.7) -> None:
        self.store = store
        self.dense = dense
        self.alpha = alpha
        self._bm25: BM25Index | None = None
        self._bm25_key: int = -1

    def _index(self) -> BM25Index:
        key = self.store.stats()["chunks"]
        if self._bm25 is None or key != self._bm25_key:
            self._bm25 = BM25Index(self.store.all_chunks())
            self._bm25_key = key
        return self._bm25

    def invalidate(self) -> None:
        """Drop the cached BM25 index (call after index changes)."""
        self._bm25 = None
        self._bm25_key = -1

    def retrieve(
        self, query: ProcessedQuery, top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievedChunk]:
        """Return fused top-k results."""
        pool = max(top_k * 3, 10)
        dense_hits = {h.chunk.chunk_id: h for h in self.dense.retrieve(query, pool, document_ids)}

        lexical: dict[str, float] = {}
        if query.tokens:
            bm = self._index()
            raw = bm.scores(query.tokens)
            top = max(raw, default=0.0)
            if top > 0:
                allowed = set(document_ids) if document_ids else None
                ranked = sorted(zip(bm.chunks, raw, strict=True), key=lambda x: x[1], reverse=True)
                for chunk, score in ranked[:pool]:
                    if score > 0 and (allowed is None or chunk.document_id in allowed):
                        lexical[chunk.chunk_id] = score / top
                        dense_hits.setdefault(
                            chunk.chunk_id, RetrievedChunk(chunk=chunk, score=0.0, dense_score=0.0)
                        )

        fused: list[RetrievedChunk] = []
        for cid, hit in dense_hits.items():
            lex = lexical.get(cid, 0.0)
            hit.lexical_score = lex
            hit.score = self.alpha * hit.dense_score + (1 - self.alpha) * lex
            fused.append(hit)
        fused.sort(key=lambda h: h.score, reverse=True)
        return fused[:top_k]
