"""Sentence-aware chunking with character-based overlap."""

from __future__ import annotations

import re

_PARA_SPLIT = re.compile(r"\n\s*\n")


def split_sentences(text: str) -> list[str]:
    """Split Persian/English text into sentence-like units.

    Single newlines are treated as hard line wraps (typical in PDF text layers) and joined
    with a space; blank lines separate paragraphs.
    """
    units: list[str] = []
    for para in _PARA_SPLIT.split(text):
        flat = re.sub(r"\s*\n\s*", " ", para).strip()
        units += [s.strip() for s in re.split(r"(?<=[.!؟?؛])\s+", flat) if s and s.strip()]
    return units


def _hard_split(sentence: str, size: int) -> list[str]:
    words = sentence.split()
    out: list[str] = []
    cur = ""
    for w in words:
        while len(w) > size:  # a single token (URL, OCR garbage) longer than a chunk
            if cur:
                out.append(cur)
                cur = ""
            out.append(w[:size])
            w = w[size:]
        if not w:
            continue
        if cur and len(cur) + 1 + len(w) > size:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    """Split ``text`` into chunks of at most ~``chunk_size`` chars with ``overlap`` carry-over."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size // 2))
    units: list[str] = []
    for s in split_sentences(text):
        units.extend(_hard_split(s, chunk_size) if len(s) > chunk_size else [s])
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        add = len(unit) + (1 if current else 0)
        if current and length + add > chunk_size:
            chunks.append(" ".join(current))
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            while carry and sum(len(c) + 1 for c in carry) + len(unit) > chunk_size:
                carry.pop(0)  # the overlap must never push the next chunk past chunk_size
            current, length = carry, sum(len(c) + 1 for c in carry)
            add = len(unit) + (1 if current else 0)
        current.append(unit)
        length += add
    if current:
        tail = " ".join(current)
        if not chunks or tail != chunks[-1]:
            chunks.append(tail)
    return chunks
