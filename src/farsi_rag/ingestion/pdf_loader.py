"""PDF parsing with PyMuPDF: text, tables, embedded images and OCR fallback for scans."""

from __future__ import annotations

import io
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF
from PIL import Image

from farsi_rag.ingestion.persian_ocr import PersianOCR, to_rgb
from farsi_rag.ingestion.table_extractor import extract_tables
from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


@dataclass
class ExtractedImage:
    """An image pulled from a page (embedded figure or rendered scan)."""

    path: Path
    page: int
    index: int
    width: int
    height: int
    ocr_text: str = ""
    is_scan_page: bool = False


@dataclass
class ParsedPage:
    """Parsed content of one page."""

    page_number: int  # 1-based
    text: str = ""
    ocr_used: bool = False
    tables: list[str] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)


class EmptyDocumentError(ValueError):
    """Raised when a document yields no pages or no usable content."""


def load_pdf(
    path: str | Path,
    document_id: str,
    settings: Settings | None = None,
    ocr: PersianOCR | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> list[ParsedPage]:
    """Parse a PDF into pages. Scanned pages (little text) are rendered and OCR'd."""
    settings = settings or get_settings()
    ocr = ocr or PersianOCR(settings)
    img_dir = settings.interim_dir / "images" / document_id
    ocr_dir = settings.interim_dir / "ocr" / document_id
    img_dir.mkdir(parents=True, exist_ok=True)
    ocr_dir.mkdir(parents=True, exist_ok=True)

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise EmptyDocumentError(f"cannot open PDF: {exc}") from exc
    try:
        if doc.needs_pass:  # must be checked before touching pages
            raise EmptyDocumentError("PDF is password protected")
        if doc.page_count == 0:
            raise EmptyDocumentError("PDF has no pages")
        pages = _parse_pages(doc, document_id, settings, ocr, progress, img_dir, ocr_dir)
    finally:
        doc.close()

    if not any(p.text.strip() or p.tables or p.images for p in pages):
        raise EmptyDocumentError("no extractable content (empty document)")
    return pages


def _parse_pages(
    doc: pymupdf.Document,
    document_id: str,
    settings: Settings,
    ocr: PersianOCR,
    progress: Callable[[str, float], None] | None,
    img_dir: Path,
    ocr_dir: Path,
) -> list[ParsedPage]:
    # Images that repeat on many pages (logos, letterheads) are decoration, not content.
    usage: Counter[int] = Counter()
    if doc.page_count > settings.repeated_image_max_pages:
        for page in doc:
            usage.update({info[0] for info in page.get_images(full=True)})
    decorative = {x for x, n in usage.items() if n > settings.repeated_image_max_pages}

    pages: list[ParsedPage] = []
    for i, page in enumerate(doc):
        pno = i + 1
        parsed = ParsedPage(page_number=pno)
        text = page.get_text("text") or ""
        scanned = _looks_scanned(page, text, settings)

        if scanned:
            pix = page.get_pixmap(dpi=settings.ocr_dpi)
            with Image.open(io.BytesIO(pix.tobytes("png"))) as raw:
                pil = to_rgb(raw, settings.max_image_side_px)
            scan_path = ocr_dir / f"page_{pno}.png"
            pil.save(scan_path)
            text = ocr.image_to_text(pil)
            parsed.ocr_used = True
            parsed.images.append(
                ExtractedImage(
                    path=scan_path, page=pno, index=0, width=pil.width, height=pil.height,
                    ocr_text=text, is_scan_page=True,
                )
            )  # fmt: skip
        else:
            parsed.tables = extract_tables(page)
            parsed.images = _extract_embedded_images(
                doc, page, pno, img_dir, settings, ocr, decorative
            )
        parsed.text = text
        pages.append(parsed)
        if progress:
            progress("parsing", pno / doc.page_count)
    return pages


def _looks_scanned(page: pymupdf.Page, text: str, settings: Settings) -> bool:
    """True when the page has (almost) no text layer and needs OCR.

    A page with a short caption plus a *small* embedded figure is a normal digital page, not a
    scan; treating it as one would discard its figures and tables.
    """
    stripped = text.strip()
    if len(stripped) >= settings.ocr_min_text_chars:
        return False
    if not stripped:
        return True
    try:
        page_area = abs(page.rect) or 1.0
        covered = max(
            (abs(pymupdf.Rect(info["bbox"])) for info in page.get_image_info()), default=0.0
        )
    except Exception:  # noqa: BLE001
        return True
    return covered / page_area >= 0.5 or covered == 0.0


def _extract_embedded_images(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    pno: int,
    out_dir: Path,
    settings: Settings,
    ocr: PersianOCR,
    skip_xrefs: set[int] | frozenset[int] = frozenset(),
) -> list[ExtractedImage]:
    results: list[ExtractedImage] = []
    seen: set[int] = set()
    idx = 0
    for info in page.get_images(full=True):
        xref = info[0]
        if xref in seen or xref in skip_xrefs:
            continue
        seen.add(xref)
        try:
            data = doc.extract_image(xref)
            with Image.open(io.BytesIO(data["image"])) as raw:
                raw.load()
                if min(raw.size) < settings.min_image_size_px:
                    continue
                pil = to_rgb(raw, settings.max_image_side_px)
            idx += 1
            out = out_dir / f"page_{pno}_figure_{idx}.png"
            pil.save(out)
            results.append(
                ExtractedImage(
                    path=out, page=pno, index=idx - 1, width=pil.width, height=pil.height,
                    ocr_text=ocr.image_to_text(pil),
                )
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            logger.warning("skipping image xref=%s on page %s: %s", xref, pno, exc)
    return results
