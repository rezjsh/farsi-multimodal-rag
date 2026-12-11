"""Persian text normalization (manual implementation, no hard Hazm dependency).

Handles Arabic/Persian letter unification, digits, punctuation, whitespace,
optional diacritic removal and configurable ZWNJ handling.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

ZWNJ = "‌"
ZWJ = "‍"

ZwnjMode = Literal["preserve", "normalize", "remove"]

_CHAR_MAP = {
    "ي": "ی", "ى": "ی", "ئ": "ئ", "ك": "ک",
    "ہ": "ه", "ە": "ه", "ۀ": "ه", "ة": "ه",
    "ۃ": "ه",
    "أ": "ا", "إ": "ا", "ٱ": "ا",
    "ؤ": "و",
}  # fmt: skip

_DIGIT_MAP = {}
for _i, _c in enumerate("۰۱۲۳۴۵۶۷۸۹"):
    _DIGIT_MAP[_c] = str(_i)
for _i, _c in enumerate("٠١٢٣٤٥٦٧٨٩"):
    _DIGIT_MAP[_c] = str(_i)
_TO_PERSIAN_DIGITS = {str(i): c for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
_FA_TABLE = str.maketrans(_TO_PERSIAN_DIGITS)
# group 1: a Latin token that contains digits (GPT-4, COVID-19, v2.1) - kept as is;
# group 2: a plain digit run - converted to Persian digits.
_DIGIT_RUN_RE = re.compile(r"((?=[A-Za-z0-9_.-]*[0-9])[A-Za-z][A-Za-z0-9_.-]*)|([0-9]+)")
_TOKEN_RE = re.compile(r"[^\W_]+(?:[.٫][^\W_]+)*")

_PUNCT_MAP = {",": "،", "٬": "،", ";": "؛", "?": "؟", "٫": "."}
_DIACRITICS_RE = re.compile("[ً-ْٰـ]")  # harakat, superscript alef, tatweel
_CONTROL_RE = re.compile("[​‎‏‪-‮⁦-⁩﻿­]")
_MULTI_SPACE_RE = re.compile(r"[ \t  - ]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([،؛؟.!:])")
# Common prefixes/suffixes that take ZWNJ in standard Persian orthography.
_L = "\u0621-\u064a\u0671-\u06d3"  # Arabic-script letters only (no digits/punctuation)
_ZWNJ_PREFIX_RE = re.compile(rf"\b(می|نمی)[ \t]+(?=[{_L}]{{2}})")
_ZWNJ_SUFFIX_RE = re.compile(
    rf"(?<=[{_L}])[ \t]+(ها|های|هایی|ام|ات|اش|ایم|اید|اند|تر|ترین)\b(?![{_L}])"
)


@dataclass(frozen=True)
class NormalizerConfig:
    """Options for :class:`PersianNormalizer`."""

    remove_diacritics: bool = True
    zwnj_mode: ZwnjMode = "preserve"  # preserve | normalize | remove
    digits: Literal["persian", "latin", "keep"] = "persian"
    normalize_punctuation: bool = True
    normalize_alef_hamza: bool = True


class PersianNormalizer:
    """Normalize Persian text for display (default) or indexing."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.config = config or NormalizerConfig()

    def normalize(self, text: str) -> str:
        """Return normalized text according to the configuration."""
        if not text:
            return ""
        cfg = self.config
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # PDF text layers often carry Arabic Presentation Forms (ﻓﻨﯽ); NFKC maps them to base letters.
        text = unicodedata.normalize("NFKC", text)
        text = _CONTROL_RE.sub("", text)
        text = text.replace(ZWJ, "")

        mapping = dict(_CHAR_MAP)
        if not cfg.normalize_alef_hamza:
            for k in ("أ", "إ", "ٱ", "ؤ"):
                mapping.pop(k, None)
        text = text.translate(str.maketrans(mapping))

        if cfg.remove_diacritics:
            text = _DIACRITICS_RE.sub("", text)
        else:
            text = text.replace("ـ", "")  # tatweel never meaningful

        text = self._digits(text)
        if cfg.normalize_punctuation:
            text = self._punct(text)

        text = self._zwnj(text)
        text = self._whitespace(text)
        return text

    # -- helpers -------------------------------------------------------
    def _digits(self, text: str) -> str:
        mode = self.config.digits
        if mode == "keep":
            return text
        text = text.translate(str.maketrans(_DIGIT_MAP))  # everything -> Western digits first
        if mode == "persian":

            def to_fa(m: re.Match[str]) -> str:
                return m.group(1) or m.group(2).translate(_FA_TABLE)

            text = _DIGIT_RUN_RE.sub(to_fa, text)
        return text

    def _punct(self, text: str) -> str:
        # Only convert ASCII punctuation that follows a Persian *letter*; commas/periods inside
        # numbers ("1,200", "3.14") and Latin text stay untouched.
        def repl(m: re.Match[str]) -> str:
            return _PUNCT_MAP[m.group(1)]

        text = re.sub(rf"(?<=[{_L}])([,;?])", repl, text)
        text = re.sub(rf"(?<=[{_L}][ \t])([,;?])", repl, text)
        text = re.sub(r"(?<=[0-9۰-۹])٬(?=[0-9۰-۹])", ",", text)  # Arabic thousands separator
        text = text.replace("٬", "،").replace("٫", ".")
        text = text.replace("«\u200c", "«").replace("\u200c»", "»")
        return text

    def _zwnj(self, text: str) -> str:
        mode = self.config.zwnj_mode
        if mode == "remove":
            return text.replace(ZWNJ, "")
        if mode == "normalize":
            # Treat ZWNJ as a space-like token so "می‌روم", "می روم", "میروم" index alike.
            return text.replace(ZWNJ, " ")
        # preserve: collapse duplicates, strip at word edges, and repair common missing ZWNJ.
        text = re.sub(f"{ZWNJ}+", ZWNJ, text)
        text = re.sub(rf"{ZWNJ}(?=\s|$)|(?<=\s){ZWNJ}|^{ZWNJ}", "", text)
        text = _ZWNJ_PREFIX_RE.sub(lambda m: m.group(1) + ZWNJ, text)
        text = _ZWNJ_SUFFIX_RE.sub(lambda m: ZWNJ + m.group(1), text)
        return text

    @staticmethod
    def _whitespace(text: str) -> str:
        text = _MULTI_SPACE_RE.sub(" ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = _MULTI_NL_RE.sub("\n\n", text)
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        return text.strip()


def normalize_for_display(text: str, remove_diacritics: bool = True) -> str:
    """Normalize for display: keeps ZWNJ and hamza/alef variants so quotes stay faithful."""
    return PersianNormalizer(
        NormalizerConfig(
            remove_diacritics=remove_diacritics, zwnj_mode="preserve", normalize_alef_hamza=False
        )
    ).normalize(text)


def normalize_for_index(text: str, zwnj_mode: ZwnjMode = "normalize") -> str:
    """Aggressive normalization for embedding/lexical matching."""
    return PersianNormalizer(
        NormalizerConfig(remove_diacritics=True, zwnj_mode=zwnj_mode)
    ).normalize(text)


def tokenize(text: str) -> list[str]:
    """Word/number tokenizer on index-normalized text.

    ``\\w`` already covers Arabic-script letters and digits. Persian punctuation
    (``، ؛ ؟ ٪``) is not a word character and must never be glued to a token, and a decimal
    such as ``۹۲.۴`` stays one token.
    """
    return _TOKEN_RE.findall(normalize_for_index(text))
