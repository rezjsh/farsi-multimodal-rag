"""Standalone image files (PNG/JPG): copy into interim storage and OCR."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from farsi_rag.ingestion.pdf_loader import EmptyDocumentError, ExtractedImage, ParsedPage
from farsi_rag.ingestion.persian_ocr import PersianOCR, to_rgb
from farsi_rag.settings import Settings, get_settings


def load_image(
    path: str | Path,
    document_id: str,
    settings: Settings | None = None,
    ocr: PersianOCR | None = None,
) -> list[ParsedPage]:
    """Load an image file as a single-page document."""
    settings = settings or get_settings()
    ocr = ocr or PersianOCR(settings)
    try:
        with Image.open(path) as src:
            src.load()
            pil = to_rgb(src, settings.max_image_side_px)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise EmptyDocumentError(f"cannot read image: {exc}") from exc
    out_dir = settings.interim_dir / "images" / document_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "page_1_figure_1.png"
    pil.save(out)
    text = ocr.image_to_text(pil)
    page = ParsedPage(page_number=1, text=text, ocr_used=True)
    page.images.append(
        ExtractedImage(
            path=out, page=1, index=0, width=pil.width, height=pil.height,
            ocr_text=text, is_scan_page=True,
        )
    )  # fmt: skip
    return [page]
