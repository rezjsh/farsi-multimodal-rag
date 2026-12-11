"""Lightweight reranker (no extra model): fused score + query-term coverage."""

from __future__ import annotations

from farsi_rag.indexing.schemas import RetrievedChunk
from farsi_rag.ingestion.persian_normalizer import tokenize
from farsi_rag.retrieval.query_processor import ProcessedQuery


def coverage(query: ProcessedQuery, chunk_text: str) -> float:
    """Fraction of query content tokens present in the chunk."""
    if not query.tokens:
        return 0.0
    chunk_tokens = set(tokenize(chunk_text))
    return sum(1 for t in query.tokens if t in chunk_tokens) / len(query.tokens)


class Reranker:
    """Reorders candidates by a blend of retrieval score and term coverage."""

    def __init__(self, coverage_weight: float = 0.35) -> None:
        self.w = coverage_weight

    def rerank(self, query: ProcessedQuery, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return hits sorted by blended score (scores are updated in place)."""
        for h in hits:
            cov = coverage(query, h.chunk.index_text or h.chunk.text)
            h.score = (1 - self.w) * h.score + self.w * cov
        return sorted(hits, key=lambda h: h.score, reverse=True)
