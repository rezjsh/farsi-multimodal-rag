"""Generate the small Persian test fixtures (PDF + PNG) used by the tests and demos.

Requires a font with Arabic-script glyphs (DejaVu Sans works; Vazirmatn is preferred if
``app/assets/Vazirmatn-Regular.ttf`` exists). Text shaping is done by MuPDF's HTML engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

PAGE1 = """
<div dir="rtl" style="font-size:14pt; text-align:right; font-family:fa;">
<h2>گزارش فنی سامانهٔ تشخیص متن فارسی</h2>
<p>این گزارش نتایج ارزیابی مدل‌های جاسازی متن فارسی را شرح می‌دهد. دقت مدل حکیم در آزمون نهایی ۹۲.۴ درصد بوده است.</p>
<p>مجموعه‌داده شامل ۱۲۰۰ سند فارسی است که در سال ۱۴۰۲ گردآوری شد. زمان میانگین پاسخ‌گویی سامانه ۱۲۰ میلی‌ثانیه گزارش شده است.</p>
<p>شکل ۱: نمودار مقایسهٔ دقت مدل‌ها در پنج دور آزمون.</p>
</div>
"""

PAGE2 = """
<div dir="rtl" style="font-size:14pt; text-align:right; font-family:fa;">
<h2>جدول نتایج</h2>
<p>جدول ۱ دقت و زمان پاسخ سه مدل را نشان می‌دهد.</p>
<table border="1" cellpadding="6" style="border-collapse:collapse; width:100%;">
<tr><td>مدل</td><td>دقت (درصد)</td><td>زمان (میلی‌ثانیه)</td></tr>
<tr><td>حکیم</td><td>۹۲.۴</td><td>۱۲۰</td></tr>
<tr><td>بی‌جی‌ای</td><td>۹۰.۱</td><td>۱۸۰</td></tr>
<tr><td>پایه</td><td>۸۴.۷</td><td>۹۰</td></tr>
</table>
</div>
"""


def _font_file() -> str:
    # DejaVu keeps the PDF text layer extractable (see create_golden_dataset._font).
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).exists():
            return cand
    vaz = ROOT / "app" / "assets" / "Vazirmatn-Regular.ttf"
    if vaz.exists():
        return str(vaz)
    raise SystemExit("No Arabic-capable font found; install fonts-dejavu-core")


def _page(doc: pymupdf.Document, html: str, font: str) -> None:
    page = doc.new_page()
    css = f"@font-face {{ font-family: fa; src: url({Path(font).name}); }}"
    arch = pymupdf.Archive(str(Path(font).parent))
    page.insert_htmlbox(pymupdf.Rect(40, 40, 555, 800), html, css=css, archive=arch)


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    font = _font_file()
    doc = pymupdf.open()
    _page(doc, PAGE1, font)
    _page(doc, PAGE2, font)
    doc.save(FIXTURES / "sample_fa.pdf")
    # Image fixture: a rasterised page (works for OCR smoke tests when Tesseract has `fas`).
    pix = doc[0].get_pixmap(dpi=150)
    pix.save(FIXTURES / "sample_fa_image.png")
    print("wrote", FIXTURES / "sample_fa.pdf", "and sample_fa_image.png", file=sys.stderr)


if __name__ == "__main__":
    main()
