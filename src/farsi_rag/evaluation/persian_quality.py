"""Persian-specific answer quality checks."""

from __future__ import annotations

import re

_TAG = re.compile(r"\[[^\[\]]*\]")
_PERSIAN_LETTER = re.compile(r"[؀-ۿ]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_ARABIC_VARIANTS = re.compile(r"[يكةىإأ]")


def persian_ratio(text: str) -> float:
    """Share of letters that are Persian/Arabic-script (citation tags excluded)."""
    plain = _TAG.sub("", text)
    fa, en = len(_PERSIAN_LETTER.findall(plain)), len(_LATIN_LETTER.findall(plain))
    return fa / (fa + en) if (fa + en) else 0.0


def has_arabic_variants(text: str) -> bool:
    """True if the answer contains Arabic yeh/kaf/heh variants instead of Persian forms."""
    return bool(_ARABIC_VARIANTS.search(text))


def persian_quality(answer: str) -> dict[str, float]:
    """Metrics averaged in the evaluation report."""
    return {
        "persian_ratio": persian_ratio(answer),
        "arabic_variant_free": 0.0 if has_arabic_variants(answer) else 1.0,
    }
