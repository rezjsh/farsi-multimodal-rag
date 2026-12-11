"""Result filters."""

from __future__ import annotations

from farsi_rag.indexing.schemas import RetrievedChunk


def filter_by_score(hits: list[RetrievedChunk], min_score: float) -> list[RetrievedChunk]:
    """Drop hits below a minimum score."""
    return [h for h in hits if h.score >= min_score]


def dedupe(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Remove duplicate chunk ids, keeping the best-scored."""
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for h in sorted(hits, key=lambda x: x.score, reverse=True):
        if h.chunk.chunk_id not in seen:
            seen.add(h.chunk.chunk_id)
            out.append(h)
    return out
