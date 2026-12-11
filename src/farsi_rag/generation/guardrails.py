"""Guardrails: refusal text, retrieval sufficiency and refusal detection."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from farsi_rag.indexing.schemas import RetrievedChunk
from farsi_rag.ingestion.persian_normalizer import normalize_for_index

PROMPT_DIR = Path(__file__).parent / "prompts"
_FALLBACK_REFUSAL = "با اطلاعات موجود نمی‌توانم به این سؤال پاسخ دقیقی بدهم."


@lru_cache
def load_prompt(name: str) -> str:
    """Load a prompt template from the prompts folder."""
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


def refusal_message() -> str:
    """The mandated refusal sentence."""
    try:
        return load_prompt("refusal_fa.txt")
    except OSError:
        return _FALLBACK_REFUSAL


def is_refusal(text: str) -> bool:
    """True if the text contains the refusal sentence (spelling/ZWNJ-insensitive)."""
    return normalize_for_index(refusal_message()) in normalize_for_index(text or "")


def retrieval_is_sufficient(hits: list[RetrievedChunk], min_relevance: float) -> bool:
    """Cheap pre-LLM check: refuse without calling the model when nothing relevant was found."""
    if not hits:
        return False
    best = max(h.score for h in hits)
    has_lexical = any(h.lexical_score > 0 for h in hits)
    return best >= min_relevance and (has_lexical or best >= 2 * min_relevance)
