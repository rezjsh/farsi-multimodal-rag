"""Retrieval metrics (binary relevance), implemented locally."""

from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant items found in the top-k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the top-k that are relevant (denominator is k)."""
    if k <= 0:
        return 0.0
    return len([r for r in retrieved[:k] if r in relevant]) / k


def reciprocal_rank_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1/rank of the first relevant item within top-k, else 0."""
    for i, r in enumerate(retrieved[:k], start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(retrieved[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(retrieved: list[str], relevant: set[str]) -> dict[str, float]:
    """All required retrieval metrics for one query."""
    return {
        "recall@1": recall_at_k(retrieved, relevant, 1),
        "recall@3": recall_at_k(retrieved, relevant, 3),
        "recall@5": recall_at_k(retrieved, relevant, 5),
        "precision@5": precision_at_k(retrieved, relevant, 5),
        "mrr@5": reciprocal_rank_at_k(retrieved, relevant, 5),
        "ndcg@5": ndcg_at_k(retrieved, relevant, 5),
    }
