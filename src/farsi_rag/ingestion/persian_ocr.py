"""Persian OCR via Tesseract (language ``fas``), failing soft."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageOps

from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


class OCRUnavailableError(RuntimeError):
    """Raised (and caught by callers) when Tesseract or its language data is missing."""


def tesseract_status(language: str | None = None) -> dict[str, object]:
    """Report whether Tesseract and the Persian language pack are installed."""
    language = language or get_settings().ocr_language
    if shutil.which("tesseract") is None:
        return {"available": False, "language_ok": False, "detail": "tesseract binary not found"}
    try:
        import pytesseract

        langs = pytesseract.get_languages(config="")
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "language_ok": False, "detail": str(exc)}
    needed = set(language.split("+"))
    return {"available": True, "language_ok": needed.issubset(set(langs)), "languages": langs}


def to_rgb(img: Image.Image, max_side: int = 0) -> Image.Image:
    """Upright, opaque RGB copy of an image.

    * applies EXIF orientation (phone photos),
    * composites transparency over white (a plain ``convert("RGB")`` turns it black),
    * optionally downscales so the longest side is at most ``max_side`` pixels.
    """
    img = ImageOps.exif_transpose(img) or img
    if img.mode in ("RGBA", "LA", "P") and (img.mode != "P" or "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return img


def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Grayscale + autocontrast; upscale small images for better recognition."""
    img = ImageOps.exif_transpose(img).convert("L")
    img = ImageOps.autocontrast(img)
    if max(img.size) < 1200:
        scale = 1200 / max(img.size)
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS
        )
    return img


class PersianOCR:
    """Wraps pytesseract; returns an empty string instead of raising on failure."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._warned = False

    def image_to_text(self, image: Image.Image | str | Path) -> str:
        """OCR a PIL image or image path."""
        try:
            import pytesseract

            if not isinstance(image, Image.Image):
                image = Image.open(image)
            prepared = preprocess_for_ocr(image)
            lang = self.settings.ocr_language
            cfg = f"--psm {self.settings.ocr_psm}"
            timeout = self.settings.ocr_timeout_s
            try:
                return pytesseract.image_to_string(
                    prepared, lang=lang, config=cfg, timeout=timeout
                ).strip()
            except pytesseract.TesseractError:
                if "+" not in lang and lang != "eng":
                    logger.warning("OCR lang %s failed; retrying with %s+eng", lang, lang)
                    return pytesseract.image_to_string(
                        prepared, lang=f"{lang}+eng", config=cfg, timeout=timeout
                    ).strip()
                raise
        except Exception as exc:  # noqa: BLE001 - OCR must never crash ingestion
            if not self._warned:
                logger.error(
                    "Persian OCR failed (%s). Install Tesseract and the 'fas' language pack.", exc
                )
                self._warned = True
            return ""
