"""Citation parsing and validation against retrieved context."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from farsi_rag.indexing.schemas import RetrievedChunk
from farsi_rag.ingestion.persian_normalizer import (
    NormalizerConfig,
    PersianNormalizer,
    normalize_for_index,
)

_TAG_RE = re.compile(
    r"\[\s*([^\[\]]+?)\s*[,،]\s*(?:page|p\.?|صفحه|صفحهٔ|صفحة)\s*([0-9۰-۹٠-٩]+)\s*\]",
    re.IGNORECASE,
)
_digits = PersianNormalizer(NormalizerConfig(digits="latin", zwnj_mode="preserve"))


class Citation(BaseModel):
    """A validated citation pointing to retrieved evidence."""

    file_name: str
    page: int
    kind: str = "text"
    chunk_ids: list[str] = Field(default_factory=list)
    snippet: str = ""

    @property
    def label(self) -> str:
        return f"{self.file_name}، صفحه {self.page}"


def parse_tags(answer: str) -> list[tuple[str, int]]:
    """Extract (file_name, page) pairs from ``[file, page N]`` tags in order of appearance."""
    out: list[tuple[str, int]] = []
    for m in _TAG_RE.finditer(answer or ""):
        page = int(_digits.normalize(m.group(2)))
        pair = (m.group(1).strip(), page)
        if pair not in out:
            out.append(pair)
    return out


def _name_key(name: str) -> str:
    """Comparison key tolerant to the small changes LLMs make to Persian file names
    (ZWNJ vs space, Arabic vs Persian letters, digits, case, underscores)."""
    return normalize_for_index(name.replace("_", " ")).casefold().replace(" ", "")


def build_citations(
    answer: str, hits: list[RetrievedChunk]
) -> tuple[list[Citation], list[tuple[str, int]]]:
    """Return (valid citations, invalid tags) by matching tags to retrieved chunks."""
    valid: list[Citation] = []
    invalid: list[tuple[str, int]] = []
    for file_name, page in parse_tags(answer):
        key = _name_key(file_name)
        matches = [h for h in hits if h.chunk.page == page and _name_key(h.chunk.file_name) == key]
        if not matches:
            invalid.append((file_name, page))
            continue
        best = matches[0].chunk
        canonical = best.file_name  # report the real file name, not the model's spelling
        if any(v.file_name == canonical and v.page == page for v in valid):
            continue
        valid.append(
            Citation(
                file_name=canonical, page=page, kind=best.kind,
                chunk_ids=[h.chunk.chunk_id for h in matches],
                snippet=best.text[:240],
            )
        )  # fmt: skip
    return valid, invalid


def strip_invalid_tags(answer: str, invalid: list[tuple[str, int]]) -> str:
    """Remove hallucinated citation tags from the answer text."""
    if not invalid:
        return answer

    def repl(m: re.Match[str]) -> str:
        pair = (m.group(1).strip(), int(_digits.normalize(m.group(2))))
        return "" if pair in invalid else m.group(0)

    return re.sub(r"[ \t]{2,}", " ", _TAG_RE.sub(repl, answer)).strip()
