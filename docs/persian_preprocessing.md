# Persian preprocessing

Implemented in `src/farsi_rag/ingestion/persian_normalizer.py` (manual implementation; Hazm is *not*
required — Hazm ≤ 0.10 pins `numpy==1.24.3`, which conflicts with the rest of the stack, so it is only
an optional extra).

## What is normalized

| Issue | Handling |
|-------|----------|
| Arabic Yeh `ي` / `ى` | → Persian `ی` |
| Arabic Kaf `ك` | → Persian `ک` |
| Heh variants `ة ہ ە ۀ ۃ` | → `ه` |
| Alef/Hamza `أ إ ٱ` | → `ا` (configurable); `آ` is kept |
| Presentation forms (PDF text layers, e.g. `ﻣ ﻦ`) | Unicode NFKC |
| Digits | Persian `۰-۹`, Arabic-Indic `٠-٩`, Western `0-9` → configurable target (`persian` default, `latin`, `keep`) |
| Punctuation | `,` `;` `?` and Arabic variants → `،` `؛` `؟` |
| Whitespace | Collapsed; zero-width/control characters and soft hyphens removed |
| Diacritics (harakat, tatweel) | Removed when `REMOVE_DIACRITICS=true` |
| ZWNJ (نیم‌فاصله) | See below |

## ZWNJ handling

Persian orthography uses U+200C inside words (`می‌شود`, `کتاب‌ها`), but users and many PDFs write a space or nothing instead, which breaks lexical matching and weakens embeddings.

| Mode | Behaviour | Used for |
|------|-----------|----------|
| `preserve` (default) | Keep meaningful ZWNJ; collapse duplicates, strip ZWNJ at word edges, and repair a missing ZWNJ after `می`/`نمی` and before common suffixes (`ها`, `های`, `تر`, …) written with a space | Text shown to the user and sent to the LLM |
| `normalize` | Replace ZWNJ with a space, so `می‌روم` and `می روم` index identically | Indexing copy (`INDEX_ZWNJ_MODE`, default `normalize`) and queries |
| `remove` | Delete all ZWNJ (`می‌روم` → `میروم`) | Optional, for strictly lexical setups |

Each chunk stores both `text` (display) and `index_text` (indexing copy), and queries go through the
same index normalization, so `می‌شود` and `می شود` match each other.

## Usage

```python
from farsi_rag.ingestion.persian_normalizer import PersianNormalizer, NormalizerConfig

n = PersianNormalizer(NormalizerConfig(zwnj_mode="preserve", digits="persian"))
n.normalize("كتاب ها ١٢٣ مي شود")  # -> "کتاب‌ها ۱۲۳ می‌شود"
```

Tests: `tests/unit/test_persian_normalizer.py`. Exploration: `notebooks/01_persian_normalization.ipynb`.

## OCR notes

`persian_ocr.py` runs Tesseract with `OCR_LANGUAGE=fas` after light preprocessing (grayscale, autocontrast, upscaling of small images). OCR output goes through the same normalizer. If Tesseract or the `fas` data is missing, the failure is logged and the page is indexed without text rather than aborting the upload.
