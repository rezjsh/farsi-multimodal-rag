"""Query preprocessing: normalization, optional LLM rewrite, token extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

from farsi_rag.ingestion.persian_normalizer import (
    normalize_for_display,
    normalize_for_index,
    tokenize,
)

STOPWORDS = frozenset(
    "و در به از که این آن با برای را است بود شد شده می های ها یا تا هم بر یک چه چقدر چند کدام "
    "طبق بوده اند باشد بین پس اما نیز هر آیا چرا چگونه کجا کی کسی من ما شما او".split()
)


@dataclass
class ProcessedQuery:
    """A query in the forms needed by dense and lexical retrieval."""

    original: str
    display: str  # ZWNJ-preserving, shown in UI/logs
    index: str  # ZWNJ-normalized, embedded and matched lexically
    tokens: list[str] = field(default_factory=list)  # content tokens without stopwords


def process_query(question: str) -> ProcessedQuery:
    """Normalize a user question for retrieval."""
    display = normalize_for_display(question)
    index = normalize_for_index(question)
    tokens = [t for t in tokenize(question) if t not in STOPWORDS and len(t) > 1]
    return ProcessedQuery(original=question, display=display, index=index, tokens=tokens)
