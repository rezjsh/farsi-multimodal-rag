"""Image captioning for retrieval.

Groq's default text model has no vision input, so captions are built offline from
signals we can extract reliably: the figure caption line in the surrounding page text
(e.g. «شکل ۳: ...»), OCR text inside the image, and the page context.
"""

from __future__ import annotations

import re

from farsi_rag.ingestion.persian_normalizer import normalize_for_display

_CAPTION_RE = re.compile(
    r"((?:شکل|تصویر|نمودار|figure|fig\.?|chart)\s*[\d۰-۹]+[^\n]{0,160})", re.IGNORECASE
)


def find_caption_lines(page_text: str) -> list[str]:
    """Lines in the page text that look like figure/chart captions."""
    return [m.group(1).strip() for m in _CAPTION_RE.finditer(page_text or "")]


def caption_image(
    page_text: str,
    ocr_text: str,
    page: int,
    index: int,
    max_ocr_chars: int = 300,
) -> str:
    """Compose a Persian caption for an image from page text and OCR."""
    parts: list[str] = []
    captions = find_caption_lines(page_text)
    if captions:
        parts.append(captions[min(index, len(captions) - 1)])
    ocr = normalize_for_display(ocr_text)
    if ocr:
        parts.append("متن درون تصویر: " + ocr[:max_ocr_chars])
    if not parts:
        parts.append(f"تصویر یا شکل شمارهٔ {index + 1} در صفحهٔ {page}")
    return normalize_for_display(" — ".join(parts))
