"""Ingestion pipeline: file -> parsed pages -> normalized chunks + image records."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from farsi_rag.indexing.schemas import Chunk, DocumentRecord, ImageRecord, IngestionResult
from farsi_rag.ingestion.chunker import chunk_text
from farsi_rag.ingestion.image_captioner import caption_image
from farsi_rag.ingestion.image_loader import load_image
from farsi_rag.ingestion.metadata import make_document_id
from farsi_rag.ingestion.pdf_loader import EmptyDocumentError, ParsedPage, load_pdf
from farsi_rag.ingestion.persian_normalizer import (
    NormalizerConfig,
    PersianNormalizer,
    ZwnjMode,
)
from farsi_rag.ingestion.persian_ocr import PersianOCR, tesseract_status
from farsi_rag.ingestion.table_extractor import split_table
from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)

ProgressFn = Callable[[str, float], None]
PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXT = PDF_EXT | IMAGE_EXT


_UNSAFE_NAME_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*\[\]]')


def safe_file_name(name: str, max_len: int = 120) -> str:
    """Sanitize an uploaded file name: no paths, control/HTML/bracket chars, bounded length.

    Persian letters are kept. Brackets are replaced because citations use ``[file, page N]``.
    """
    base = Path((name or "").replace("\\", "/")).name
    base = _UNSAFE_NAME_CHARS.sub("_", base).strip(" .")
    stem, ext = os.path.splitext(base)
    stem = stem[: max(1, max_len - len(ext))]
    return f"{stem or 'file'}{ext}"


def raw_subdir(ext: str) -> str:
    """Raw-storage subfolder for a file extension."""
    return "pdfs" if ext.lower() in PDF_EXT else "images"


class IngestionPipeline:
    """Turns an uploaded file into chunks and image records (no embedding here)."""

    def __init__(self, settings: Settings | None = None, ocr: PersianOCR | None = None) -> None:
        self.settings = settings or get_settings()
        self.ocr = ocr or PersianOCR(self.settings)
        s = self.settings
        self.display_norm = PersianNormalizer(
            NormalizerConfig(
                remove_diacritics=s.remove_diacritics,
                zwnj_mode="preserve",
                normalize_alef_hamza=False,
            )
        )
        self.index_norm = PersianNormalizer(
            NormalizerConfig(
                remove_diacritics=True,
                zwnj_mode=s.index_zwnj_mode,  # type: ignore[arg-type]
            )
        )

    # -- public ---------------------------------------------------------
    def save_raw(self, file_name: str, content: bytes) -> Path:
        """Store the uploaded bytes under data/raw/<type>/ and return the path."""
        file_name = safe_file_name(file_name)
        ext = Path(file_name).suffix.lower()
        if ext not in SUPPORTED_EXT:
            raise ValueError(f"unsupported file type: {ext or 'unknown'}")
        target_dir = self.settings.raw_dir / raw_subdir(ext)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / file_name
        target.write_bytes(content)
        return target

    def process(
        self,
        path: str | Path,
        file_name: str | None = None,
        progress: ProgressFn | None = None,
    ) -> IngestionResult:
        """Parse, OCR, normalize and chunk one file."""
        path = Path(path)
        file_name = file_name or path.name
        ext = path.suffix.lower()
        content = path.read_bytes()
        if not content:
            raise EmptyDocumentError("file is empty")
        doc_id = make_document_id(file_name, content)
        record = DocumentRecord(
            document_id=doc_id, file_name=file_name, file_type=ext.lstrip("."),
            size_bytes=len(content), path=self.settings.to_data_relative(path),
        )  # fmt: skip
        logger.info("ingesting %s (%s, %d bytes)", file_name, doc_id, len(content))

        if ext in PDF_EXT:
            pages = load_pdf(path, doc_id, self.settings, self.ocr, progress)
        elif ext in IMAGE_EXT:
            if progress:
                progress("ocr", 0.0)
            pages = load_image(path, doc_id, self.settings, self.ocr)
            if progress:
                progress("ocr", 1.0)
        else:
            raise ValueError(f"unsupported file type: {ext}")

        chunks, images = self._build(pages, record)
        self._check_ocr_yield(pages, chunks, images, record)
        record.page_count = len(pages)
        record.image_count = len(images)
        record.table_count = sum(1 for c in chunks if c.kind == "table")
        record.chunk_count = len(chunks)
        if not chunks and not images:
            raise EmptyDocumentError("no text or images could be extracted")
        self._dump_artifacts(record, chunks, images, pages)
        logger.info(
            "ingested %s: %d pages, %d chunks, %d images",
            file_name, record.page_count, len(chunks), len(images),
        )  # fmt: skip
        return IngestionResult(document=record, chunks=chunks, images=images)

    # -- internals ------------------------------------------------------
    def _build(
        self, pages: list[ParsedPage], record: DocumentRecord
    ) -> tuple[list[Chunk], list[ImageRecord]]:
        s = self.settings
        chunks: list[Chunk] = []
        images: list[ImageRecord] = []
        fname = record.file_name

        for page in pages:
            pno = page.page_number
            text = self.display_norm.normalize(page.text)
            kind = "ocr" if page.ocr_used else "text"
            for i, piece in enumerate(chunk_text(text, s.chunk_size, s.chunk_overlap), start=1):
                chunks.append(self._chunk(record, pno, kind, f"text_{i}", piece))

            for t_i, table_md in enumerate(page.tables, start=1):
                for part_i, part in enumerate(split_table(table_md, s.chunk_size * 3)):
                    suffix = f"table_{t_i}" if part_i == 0 else f"table_{t_i}_{part_i + 1}"
                    chunks.append(
                        self._chunk(record, pno, "table", suffix, self.display_norm.normalize(part))
                    )

            for img in page.images:
                fig_no = img.index + 1
                image_id = f"{fname}::page_{pno}::figure_{fig_no}"
                caption = caption_image(page.text, img.ocr_text, pno, img.index)
                images.append(
                    ImageRecord(
                        image_id=image_id, document_id=record.document_id, file_name=fname,
                        page=pno, path=self.settings.to_data_relative(img.path), caption=caption,
                        ocr_text=self.display_norm.normalize(img.ocr_text),
                        width=img.width, height=img.height,
                    )
                )  # fmt: skip
                # Caption chunk makes the image retrievable through the text index.
                if not img.is_scan_page:
                    chunks.append(
                        self._chunk(
                            record, pno, "image", f"figure_{fig_no}", caption,
                            image_id=image_id, image_path=self.settings.to_data_relative(img.path),
                        )
                    )  # fmt: skip
        return chunks, images

    def _check_ocr_yield(
        self,
        pages: list[ParsedPage],
        chunks: list[Chunk],
        images: list[ImageRecord],
        record: DocumentRecord,
    ) -> None:
        """Never report success for a scan that produced no searchable text."""
        ocr_pages = [p for p in pages if p.ocr_used]
        if not ocr_pages:
            return
        empty = [p.page_number for p in ocr_pages if not p.text.strip()]
        if not empty:
            return
        status = tesseract_status(self.settings.ocr_language)
        hint = (
            "Tesseract/language pack missing"
            if not status.get("language_ok")
            else "the scan may be too blurry or empty"
        )
        if not chunks:
            raise EmptyDocumentError(f"OCR produced no text ({hint}); nothing to index")
        pages_txt = ", ".join(map(str, empty[:10])) + ("…" if len(empty) > 10 else "")
        record.warnings.append(f"OCR returned no text for page(s) {pages_txt} ({hint}).")
        logger.warning("%s: %s", record.file_name, record.warnings[-1])

    def _chunk(
        self,
        record: DocumentRecord,
        page: int,
        kind: str,
        suffix: str,
        text: str,
        image_id: str | None = None,
        image_path: str | None = None,
    ) -> Chunk:
        return Chunk(
            chunk_id=f"{record.file_name}::page_{page}::{suffix}",
            document_id=record.document_id,
            file_name=record.file_name,
            page=page,
            kind=kind,  # type: ignore[arg-type]
            text=text,
            index_text=self.index_norm.normalize(text),
            image_id=image_id,
            image_path=image_path,
        )

    def _dump_artifacts(
        self,
        record: DocumentRecord,
        chunks: list[Chunk],
        images: list[ImageRecord],
        pages: list[ParsedPage],
    ) -> None:
        """Persist generated artifacts under data/ for inspection and rebuilds."""
        s = self.settings
        did = record.document_id
        for sub in ("extracted_text", "tables"):
            (s.interim_dir / sub).mkdir(parents=True, exist_ok=True)
        (s.processed_dir / "chunks").mkdir(parents=True, exist_ok=True)
        (s.interim_dir / "extracted_text" / f"{did}.txt").write_text(
            "\n\n".join(f"--- page {p.page_number} ---\n{p.text}" for p in pages), encoding="utf-8"
        )
        tables = [t for p in pages for t in p.tables]
        if tables:
            (s.interim_dir / "tables" / f"{did}.md").write_text(
                "\n\n".join(tables), encoding="utf-8"
            )
        payload = {
            "document": record.model_dump(),
            "chunks": [c.model_dump() for c in chunks],
            "images": [i.model_dump() for i in images],
        }
        (s.processed_dir / "chunks" / f"{did}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def remove_artifacts(self, record: DocumentRecord) -> None:
        """Delete files generated for a document (raw file included)."""
        s = self.settings
        did = record.document_id
        for p in (
            s.interim_dir / "extracted_text" / f"{did}.txt",
            s.interim_dir / "tables" / f"{did}.md",
            s.processed_dir / "chunks" / f"{did}.json",
            s.from_data_relative(record.path) if record.path else None,
        ):
            if p is None:
                continue
            p.unlink(missing_ok=True)
        for d in (s.interim_dir / "images" / did, s.interim_dir / "ocr" / did):
            shutil.rmtree(d, ignore_errors=True)


def zwnj_mode_or_default(mode: str) -> ZwnjMode:
    """Validate a ZWNJ mode string."""
    return mode if mode in ("preserve", "normalize", "remove") else "preserve"  # type: ignore[return-value]
