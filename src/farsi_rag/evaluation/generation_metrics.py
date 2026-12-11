"""Local generation metrics (no LLM judge, so they run offline and for free).

These are transparent proxies, not replacements for human review or RAGAS:
  * faithfulness      - share of answer sentences whose content words and numbers appear in context
  * answer_relevancy  - embedding cosine between question and answer (token overlap fallback)
  * answer_f1         - token F1 against the reference answer
  * citation_accuracy - Jaccard overlap between cited and expected (file, page) pairs
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from farsi_rag.generation.citation import parse_tags
from farsi_rag.generation.guardrails import is_refusal
from farsi_rag.ingestion.persian_normalizer import (
    NormalizerConfig,
    PersianNormalizer,
    normalize_for_index,
    tokenize,
)
from farsi_rag.retrieval.query_processor import STOPWORDS

_TAG_STRIP = re.compile(r"\[[^\[\]]*\]")
_NUM_RE = re.compile(r"\d+(?:[.,٫]\d+)?")
_latin_digits = PersianNormalizer(NormalizerConfig(digits="latin", zwnj_mode="normalize"))
_EXPECTED_RE = re.compile(r"^(.*?)\s*[،,]\s*(?:صفحه|page)\s*([0-9۰-۹]+)\s*$")


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def _numbers(text: str) -> set[str]:
    return set(_NUM_RE.findall(_latin_digits.normalize(text)))


def split_answer_sentences(answer: str) -> list[str]:
    """Sentences of an answer with citation tags removed."""
    plain = _TAG_STRIP.sub("", answer)
    parts = re.split(r"(?<=[.!؟?؛])\s+|\n+", plain)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def faithfulness(answer: str, context: str, threshold: float = 0.6) -> float:
    """Fraction of answer sentences supported by the context (1.0 for refusals)."""
    if is_refusal(answer):
        return 1.0
    sentences = split_answer_sentences(answer)
    if not sentences:
        return 0.0
    ctx_tokens = set(tokenize(context))
    ctx_numbers = _numbers(context)
    supported = 0
    for s in sentences:
        toks = _content_tokens(s)
        nums = _numbers(s)
        overlap = (sum(1 for t in toks if t in ctx_tokens) / len(toks)) if toks else 1.0
        nums_ok = nums.issubset(ctx_numbers)
        supported += overlap >= threshold and nums_ok
    return supported / len(sentences)


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 on normalized content tokens."""
    p, r = _content_tokens(_TAG_STRIP.sub("", prediction)), _content_tokens(reference)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(t), r.count(t)) for t in set(p) & set(r))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0


def answer_relevancy(
    question: str,
    answer: str,
    embed: Callable[[str], list[float]] | None = None,
) -> float:
    """Relevance of the answer to the question in [0, 1]."""
    if is_refusal(answer):
        return 0.0
    plain = _TAG_STRIP.sub("", answer)
    if embed is not None:
        return max(
            0.0,
            min(
                1.0,
                _cosine(embed(normalize_for_index(question)), embed(normalize_for_index(plain))),
            ),
        )
    q = set(_content_tokens(question))
    return len(q & set(tokenize(plain))) / len(q) if q else 0.0


def parse_expected_citation(label: str) -> tuple[str, int] | None:
    """Parse ``"report.pdf، صفحه ۱۲"`` into ``("report.pdf", 12)``."""
    m = _EXPECTED_RE.match(label.strip())
    if not m:
        return None
    return m.group(1).strip(), int(_latin_digits.normalize(m.group(2)))


def citation_accuracy(answer: str, expected: list[str]) -> dict[str, float]:
    """Precision / recall / Jaccard of cited (file, page) pairs against the expected ones."""
    exp = {p for p in (parse_expected_citation(e) for e in expected) if p}
    got = set(parse_tags(answer))
    if not exp:
        return {"citation_precision": 0.0, "citation_recall": 0.0, "citation_accuracy": 0.0}
    inter = len(exp & got)
    return {
        "citation_precision": inter / len(got) if got else 0.0,
        "citation_recall": inter / len(exp),
        "citation_accuracy": inter / len(exp | got),
    }
