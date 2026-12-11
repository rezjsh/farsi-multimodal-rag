"""Build the demo corpus (data/eval/demo_corpus/report.pdf) and the golden dataset.

The dataset's chunk/image ids are *computed* by ingesting the demo PDF with the real
pipeline and locating the evidence strings of every question, so ids always match the
current chunker/extractor. Re-run after changing chunking settings:

    uv run python scripts/create_golden_dataset.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from farsi_rag.evaluation.golden_dataset import GoldenExample, save_golden_dataset  # noqa: E402
from farsi_rag.ingestion.persian_normalizer import normalize_for_index  # noqa: E402
from farsi_rag.ingestion.pipeline import IngestionPipeline  # noqa: E402
from farsi_rag.settings import Settings  # noqa: E402

DEMO_DIR = ROOT / "data" / "eval" / "demo_corpus"
DEMO_PDF = DEMO_DIR / "report.pdf"
DATASET = ROOT / "data" / "eval" / "golden_dataset_fa.jsonl"
FILE_NAME = "report.pdf"
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def z(text: str) -> str:
    """Write ZWNJ as '_' in source strings for readability."""
    return text.replace("_", "‌")


# --------------------------------------------------------------------------- demo PDF
PAGES_HTML = [
    z("""
<h2>گزارش ارزیابی سامانهٔ پرسش و پاسخ فارسی</h2>
<p>این گزارش توسط آزمایشگاه پردازش زبان فارسی تهیه شده است. هدف گزارش، ارزیابی سامانهٔ پرسش و پاسخ مبتنی بر بازیابی برای اسناد فارسی است.</p>
<p>مجموعه_داده شامل ۱۲۰۰ سند فارسی است که در سال ۱۴۰۲ گردآوری شد. این اسناد از مقاله_های علمی، گزارش_های اداری و کتاب_های درسی تهیه شده_اند.</p>
<p>میانگین زمان پاسخ_گویی سامانه ۱۲۰ میلی_ثانیه گزارش شده است. کاربران می_توانند پرسش_ها را به_صورت متنی وارد کنند و نتیجه با ذکر منبع نمایش داده می_شود.</p>
"""),
    z("""
<h2>روش_شناسی</h2>
<p>اسناد پس از استخراج متن به قطعه_هایی با اندازهٔ ۷۰۰ نویسه و هم_پوشانی ۱۲۰ نویسه تقسیم می_شوند. برای بازیابی از ترکیب جست_وجوی برداری و الگوریتم BM25 استفاده شده است. وزن بخش برداری ۰.۷ در نظر گرفته شد.</p>
<p>مدل زبانی تولید پاسخ gpt-oss-20b است که از طریق سرویس Groq اجرا می_شود. دمای تولید برابر ۰.۱ تنظیم شد تا پاسخ_ها پایدار باشند.</p>
<p>برای اسناد اسکن_شده از موتور OCR تسراکت با زبان فارسی استفاده می_شود. نرخ خطای نویسه_ای OCR در آزمون داخلی ۷.۵ درصد بود.</p>
"""),
]
TABLE_PAGE_INTRO = z("<h2>نتایج</h2><p>جدول ۱: مقایسهٔ مدل_های جاسازی از نظر دقت و زمان پاسخ.</p>")
TABLE1 = [
    z("مدل|دقت (درصد)|زمان پاسخ (میلی_ثانیه)").split("|"),
    z("حکیم|۹۲.۴|۱۲۰").split("|"),
    ["BGE-M3", "۹۰.۱", "۱۸۰"],
    z("مدل پایه|۸۴.۷|۹۰").split("|"),
]
TABLE2_INTRO = z(
    "<p>جدول ۲: بازیابی در پنج نتیجهٔ برتر به تفکیک نوع پرسش. جدول ۲ نشان می_دهد که پرسش_های تصویری دشوارترین نوع بودند.</p>"
)
TABLE2 = [
    z("نوع پرسش|بازیابی در پنج نتیجه").split("|"),
    z("متنی|۰.۹۶").split("|"),
    z("جدولی|۰.۸۸").split("|"),
    z("تصویری|۰.۷۹").split("|"),
]
FIG_PAGE_TITLE = z("<h2>شکل_ها و نتیجه_گیری</h2>")
FIG3_CAPTION = z("شکل ۳: نمودار دقت مدل_ها؛ بالاترین ستون مربوط به حکیم با ۹۲.۴ درصد است.")
FIG4_CAPTION = z("شکل ۴: توزیع زمان پاسخ؛ بیشینهٔ زمان پاسخ ۴۵۰ میلی_ثانیه است.")
CONCLUSION = z("""
<h3>نتیجه_گیری</h3>
<p>استفاده از حکیم خطای بازیابی را ۱۸ درصد کاهش داد. پژوهش آینده بر پشتیبانی از جدول_های پیچیده تمرکز خواهد کرد. محدودیت اصلی این پژوهش نبود داده_های دست_نویس است.</p>
""")


def _font() -> str:
    """Font used to *render* the demo PDF.

    DejaVu Sans exposes Arabic presentation forms in its cmap, so the PDF text layer is
    extractable (the normalizer maps those forms back with NFKC). Vazirmatn shapes via
    GSUB glyphs without Unicode mappings, which garbles the extracted text, so it is only
    a fallback here (it is still the UI font).
    """
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).exists():
            return cand
    return str(ROOT / "app" / "assets" / "Vazirmatn-Regular.ttf")


def _html(page: pymupdf.Page, rect: pymupdf.Rect, body: str, font: str, size: int = 12) -> None:
    css = f"@font-face {{ font-family: fa; src: url({Path(font).name}); }}"
    html = (
        f'<div dir="rtl" style="font-family:fa; font-size:{size}pt; text-align:right;">{body}</div>'
    )
    page.insert_htmlbox(rect, html, css=css, archive=pymupdf.Archive(str(Path(font).parent)))


def _table(page: pymupdf.Page, top: float, rows: list[list[str]], font: str) -> float:
    left, right, row_h = 60.0, 535.0, 30.0
    cols = len(rows[0])
    col_w = (right - left) / cols
    for r, row in enumerate(rows):
        for c, text in enumerate(row):  # first column on the right (RTL)
            x1 = right - c * col_w
            rect = pymupdf.Rect(x1 - col_w, top + r * row_h, x1, top + (r + 1) * row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            _html(page, rect + (4, 3, -4, -2), text, font, 10)
    return top + len(rows) * row_h


def _bar_chart(path: Path, values: list[float], colors: list[tuple[int, int, int]]) -> None:
    img = Image.new("RGB", (640, 360), "white")
    d = ImageDraw.Draw(img)
    d.line([(50, 20), (50, 320), (620, 320)], fill="black", width=2)
    mx = max(values)
    for i, (v, col) in enumerate(zip(values, colors, strict=True)):
        x0 = 90 + i * 170
        d.rectangle([x0, 320 - int(270 * v / mx), x0 + 110, 320], fill=col)
    img.save(path)


def build_demo_pdf(out: Path = DEMO_PDF) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    font = _font()
    doc = pymupdf.open()
    for html in PAGES_HTML:
        page = doc.new_page()
        _html(page, pymupdf.Rect(50, 50, 545, 790), html, font)
    page = doc.new_page()  # tables
    _html(page, pymupdf.Rect(50, 50, 545, 130), TABLE_PAGE_INTRO, font)
    y = _table(page, 140, TABLE1, font)
    _html(page, pymupdf.Rect(50, y + 25, 545, y + 110), TABLE2_INTRO, font)
    _table(page, y + 120, TABLE2, font)
    page = doc.new_page()  # figures + conclusion
    _html(page, pymupdf.Rect(50, 40, 545, 90), FIG_PAGE_TITLE, font)
    with tempfile.TemporaryDirectory() as tmp:
        f3, f4 = Path(tmp) / "f3.png", Path(tmp) / "f4.png"
        _bar_chart(f3, [92.4, 90.1, 84.7], [(30, 90, 160), (90, 150, 200), (160, 190, 220)])
        _bar_chart(f4, [120, 180, 90, 450], [(60, 140, 90)] * 4)
        page.insert_image(pymupdf.Rect(150, 90, 445, 270), filename=str(f3))
        _html(page, pymupdf.Rect(50, 275, 545, 320), f"<p>{FIG3_CAPTION}</p>", font, 11)
        page.insert_image(pymupdf.Rect(150, 335, 445, 515), filename=str(f4))
        _html(page, pymupdf.Rect(50, 520, 545, 565), f"<p>{FIG4_CAPTION}</p>", font, 11)
        _html(page, pymupdf.Rect(50, 580, 545, 790), CONCLUSION, font)
        try:
            doc.subset_fonts()  # shrink the embedded font (needs fontTools; optional)
        except Exception:  # noqa: BLE001
            pass
        doc.save(out, garbage=3, deflate=True)
    doc.close()


# --------------------------------------------------------------------------- questions
H = [["حکیم", "۹۲.۴", "۱۲۰"]]  # evidence group for the model table row
Q: list[dict] = [
    # text
    dict(
        q="چه تعداد سند در مجموعه_داده گزارش وجود دارد؟",
        a="مجموعه_داده شامل ۱۲۰۰ سند فارسی است.",
        ev=[["۱۲۰۰ سند"]],
        t="text",
    ),
    dict(
        q="مجموعه_داده در چه سالی گردآوری شد؟",
        a="در سال ۱۴۰۲ گردآوری شد.",
        ev=[["سال ۱۴۰۲"]],
        t="text",
    ),
    dict(
        q="میانگین زمان پاسخ_گویی سامانه چقدر گزارش شده است؟",
        a="۱۲۰ میلی_ثانیه.",
        ev=[["۱۲۰ میلی_ثانیه گزارش"]],
        t="text",
    ),
    dict(
        q="اندازهٔ هر قطعه و میزان هم_پوشانی در تقسیم اسناد چقدر است؟",
        a="قطعه_ها ۷۰۰ نویسه و هم_پوشانی ۱۲۰ نویسه است.",
        ev=[["۷۰۰ نویسه", "۱۲۰ نویسه"]],
        t="text",
    ),
    dict(
        q="برای بازیابی از چه روشی استفاده شده است؟",
        a="ترکیب جست_وجوی برداری و الگوریتم BM25.",
        ev=[["BM25"]],
        t="text",
    ),
    dict(
        q="وزن بخش برداری در بازیابی ترکیبی چند در نظر گرفته شد؟",
        a="۰.۷",
        ev=[["وزن بخش برداری ۰.۷"]],
        t="text",
    ),
    dict(
        q="مدل زبانی تولید پاسخ چیست و از طریق کدام سرویس اجرا می_شود؟",
        a="مدل gpt-oss-20b از طریق سرویس Groq اجرا می_شود.",
        ev=[["gpt-oss-20b"]],
        t="text",
    ),
    dict(
        q="دمای تولید پاسخ روی چه مقداری تنظیم شد؟",
        a="دمای تولید ۰.۱ تنظیم شد.",
        ev=[["دمای تولید"]],
        t="text",
    ),
    dict(
        q="برای اسناد اسکن_شده از کدام موتور OCR استفاده می_شود؟",
        a="موتور OCR تسراکت با زبان فارسی.",
        ev=[["تسراکت"]],
        t="text",
    ),
    dict(
        q="این گزارش را کدام آزمایشگاه تهیه کرده است؟",
        a="آزمایشگاه پردازش زبان فارسی.",
        ev=[["آزمایشگاه پردازش زبان فارسی"]],
        t="text",
    ),
    dict(
        q="نرخ خطای نویسه_ای OCR در آزمون داخلی چقدر بود؟",
        a="۷.۵ درصد.",
        ev=[["۷.۵ درصد"]],
        t="text",
    ),
    dict(q="محدودیت اصلی پژوهش چیست؟", a="نبود داده_های دست_نویس.", ev=[["دست_نویس"]], t="text"),
    # table / numeric
    dict(
        q="طبق جدول ۱، دقت مدل حکیم چند درصد است؟", a="دقت مدل حکیم ۹۲.۴ درصد است.", ev=H, t="table"
    ),
    dict(
        q="زمان پاسخ مدل BGE-M3 طبق جدول چند میلی_ثانیه است؟",
        a="۱۸۰ میلی_ثانیه.",
        ev=[["BGE-M3", "۱۸۰"]],
        t="table",
    ),
    dict(
        q="دقت مدل پایه در جدول مقایسه چقدر است؟",
        a="۸۴.۷ درصد.",
        ev=[["مدل پایه", "۸۴.۷"]],
        t="table",
    ),
    dict(q="کدام مدل در جدول ۱ بیشترین دقت را دارد؟", a="مدل حکیم با ۹۲.۴ درصد.", ev=H, t="table"),
    dict(
        q="کدام مدل در جدول ۱ سریع_ترین زمان پاسخ را دارد؟",
        a="مدل پایه با ۹۰ میلی_ثانیه.",
        ev=[["مدل پایه", "۹۰"]],
        t="table",
    ),
    dict(
        q="طبق جدول ۲، بازیابی برای پرسش_های جدولی چقدر است؟",
        a="۰.۸۸",
        ev=[["جدولی", "۰.۸۸"]],
        t="table",
    ),
    dict(
        q="کدام نوع پرسش در جدول ۲ پایین_ترین بازیابی را دارد؟",
        a="پرسش_های تصویری با ۰.۷۹.",
        ev=[["تصویری", "۰.۷۹"]],
        t="table",
    ),
    # image / chart
    dict(
        q="طبق شکل ۳، کدام مدل بالاترین ستون را دارد؟",
        a="مدل حکیم.",
        ev=[["شکل ۳", "حکیم"]],
        t="image",
    ),
    dict(
        q="در شکل ۳ دقت مدل حکیم چند درصد است؟", a="۹۲.۴ درصد.", ev=[["شکل ۳", "۹۲.۴"]], t="image"
    ),
    dict(q="شکل ۴ چه چیزی را نشان می_دهد؟", a="توزیع زمان پاسخ.", ev=[["شکل ۴"]], t="image"),
    dict(
        q="بیشینهٔ زمان پاسخ در شکل ۴ چقدر است؟",
        a="۴۵۰ میلی_ثانیه.",
        ev=[["شکل ۴", "۴۵۰"]],
        t="image",
    ),
    dict(
        q="نمودار مقایسهٔ دقت مدل_ها در کدام شکل آمده است؟", a="در شکل ۳.", ev=[["شکل ۳"]], t="image"
    ),
    # multi-hop
    dict(
        q="تفاوت دقت حکیم و مدل پایه چند درصد است؟",
        a="۷.۷ درصد (۹۲.۴ منهای ۸۴.۷).",
        ev=[H[0], ["مدل پایه", "۸۴.۷"]],
        t="multi_hop",
    ),
    dict(
        q="مدلی که بیشترین دقت را دارد چه زمان پاسخی دارد؟",
        a="مدل حکیم با ۱۲۰ میلی_ثانیه.",
        ev=H,
        t="multi_hop",
    ),
    dict(
        q="آیا زمان پاسخ مدل حکیم با میانگین زمان پاسخ سامانه برابر است؟",
        a="بله، هر دو ۱۲۰ میلی_ثانیه است.",
        ev=[["۱۲۰ میلی_ثانیه گزارش"], H[0]],
        t="multi_hop",
    ),
    dict(
        q="حکیم خطای بازیابی را چند درصد کاهش داد و دقت آن چقدر بود؟",
        a="۱۸ درصد کاهش داد و دقت آن ۹۲.۴ درصد بود.",
        ev=[["۱۸ درصد"], H[0]],
        t="multi_hop",
    ),
    dict(
        q="مجموعه_داده در چه سالی گردآوری شد و پاسخ سامانه چند میلی_ثانیه طول می_کشد؟",
        a="در سال ۱۴۰۲ و میانگین ۱۲۰ میلی_ثانیه.",
        ev=[["سال ۱۴۰۲"], ["۱۲۰ میلی_ثانیه گزارش"]],
        t="multi_hop",
    ),
    # Persian spelling variants (Arabic yeh/kaf, Latin digits) - written literally, not via z()
    dict(
        q="مجموعه داده شامل چند سند فارسي است؟",
        a="۱۲۰۰ سند.",
        ev=[["۱۲۰۰ سند"]],
        t="spelling_variant",
        raw=True,
    ),
    dict(
        q="ميانگين زمان پاسخگويي سامانه چند ميلي ثانيه است؟",
        a="۱۲۰ میلی_ثانیه.",
        ev=[["۱۲۰ میلی_ثانیه گزارش"]],
        t="spelling_variant",
        raw=True,
    ),
    dict(
        q="طبق جدول 1 دقت مدل حكيم چقدر است؟", a="۹۲.۴ درصد.", ev=H, t="spelling_variant", raw=True
    ),
    # ZWNJ variants (space instead of half-space, or none at all)
    dict(
        q="اندازه قطعه ها و هم پوشانی چقدر است؟",
        a="۷۰۰ نویسه و ۱۲۰ نویسه.",
        ev=[["۷۰۰ نویسه", "۱۲۰ نویسه"]],
        t="zwnj",
        raw=True,
    ),
    dict(q="نرخ خطای نویسه ای OCR چقدر بود؟", a="۷.۵ درصد.", ev=[["۷.۵ درصد"]], t="zwnj", raw=True),
    dict(
        q="کاربران می توانند پرسش ها را چگونه وارد کنند؟",
        a="به_صورت متنی.",
        ev=[["به صورت متنی"]],
        t="zwnj",
        raw=True,
    ),
    # unanswerable
    dict(q="سرانهٔ مصرف انرژی در ایران چقدر است؟", a="", ev=[], t="unanswerable"),
    dict(q="پایتخت فرانسه کدام شهر است؟", a="", ev=[], t="unanswerable"),
    dict(q="هزینهٔ ماهانهٔ سرورهای این پروژه چقدر بوده است؟", a="", ev=[], t="unanswerable"),
    dict(q="دقت مدل GPT-4 در این گزارش چند درصد است؟", a="", ev=[], t="unanswerable"),
    dict(q="نویسندهٔ اصلی این گزارش چه کسی است؟", a="", ev=[], t="unanswerable"),
]


def build_dataset() -> list[GoldenExample]:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            _env_file=None,
            data_dir=str(Path(tmp) / "data"),
            embedding_backend="hash",
            enable_image_embeddings=False,
        )  # type: ignore[call-arg]
        result = IngestionPipeline(settings).process(DEMO_PDF, FILE_NAME)
    chunks = result.chunks
    print(
        f"demo corpus: {result.document.page_count} pages, {len(chunks)} chunks, "
        f"{result.document.table_count} tables, {len(result.images)} images",
        file=sys.stderr,
    )

    examples: list[GoldenExample] = []
    for i, spec in enumerate(Q, start=1):
        fix = (lambda s: s) if spec.get("raw") else z
        question = fix(spec["q"]) if not spec.get("raw") else spec["q"]
        gt = z(spec["a"]) if spec["a"] else ""
        rel: list[str] = []
        for group in spec["ev"]:
            needles = [normalize_for_index(z(g)) for g in group]
            for c in chunks:
                if all(n in c.index_text for n in needles) and c.chunk_id not in rel:
                    rel.append(c.chunk_id)
        answerable = spec["t"] != "unanswerable"
        if answerable and not rel:
            raise SystemExit(f"q_{i:03d}: no chunk contains evidence {spec['ev']}")
        by_id = {c.chunk_id: c for c in chunks}
        pages = sorted({by_id[r].page for r in rel})
        images = [by_id[r].image_id for r in rel if by_id[r].image_id]
        examples.append(
            GoldenExample(
                id=f"q_{i:03d}", question=question, ground_truth=gt or "پاسخی در سند وجود ندارد.",
                relevant_chunk_ids=rel, relevant_image_ids=images,
                expected_citations=[f"{FILE_NAME}، صفحه {str(p).translate(FA_DIGITS)}" for p in pages],
                should_answer=answerable, question_type=spec["t"],
            )
        )  # fmt: skip
    return examples


def main() -> None:
    build_demo_pdf()
    examples = build_dataset()
    save_golden_dataset(examples, DATASET)
    print(f"wrote {len(examples)} examples to {DATASET}", file=sys.stderr)


if __name__ == "__main__":
    main()
