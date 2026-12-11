# Farsi Multimodal RAG

> **سامانهٔ پرسش و پاسخ چندوجهی برای اسناد فارسی.** فایل‌های PDF، اسکن‌ها و تصاویر فارسی را بارگذاری کنید، به فارسی سؤال بپرسید و پاسخی مستند با **ارجاع به نام فایل و شمارهٔ صفحه**، جدول‌ها و تصاویر مرتبط دریافت کنید. اگر اطلاعات کافی در اسناد نباشد، سامانه پاسخ نمی‌سازد و صریحاً اعلام می‌کند: «با اطلاعات موجود نمی‌توانم به این سؤال پاسخ دقیقی بدهم.»

A production-style **Persian (Farsi) multimodal RAG** application. Upload PDFs, scanned
documents and images, ask questions in Persian, and get grounded answers with citations
(file name + page), retrieved tables and image thumbnails. Generation uses **Groq**; every
other component (embeddings, OCR, vector DB) runs locally and is free.

<!-- Replace with real screenshots after your first run -->
| Chat | Upload | Evaluation |
|------|--------|------------|
| _screenshot placeholder_ `docs/img/chat.png` | _screenshot placeholder_ `docs/img/upload.png` | _screenshot placeholder_ `docs/img/eval.png` |

## What it does

1. **Ingest** – PyMuPDF extracts text, tables and embedded figures from PDFs; scanned pages and
   image files go through Tesseract OCR (`fas`). Text is normalized with a dedicated Persian
   normalizer, chunked per page, and embedded.
2. **Index** – text/table/OCR/caption chunks and image vectors (CLIP) are stored in Chroma
   (default, no Docker) or Qdrant behind the same `VectorStore` interface.
3. **Retrieve** – hybrid dense + BM25 retrieval, light reranking, plus related images.
4. **Answer** – a Persian prompt makes Groq answer *only* from the retrieved context, cite every
   claim as `[file_name, page X]`, flag table/figure sources, and refuse when evidence is missing.
5. **Verify** – citations are validated against what was actually retrieved; unsupported answers
   are turned into the refusal sentence instead of being shown.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit RTL UI]
    UI -->|HTTP| API[FastAPI]
    UI -. local mode .-> ENG
    API --> ENG[RagEngine]

    subgraph Ingestion
      L[PDF / image loaders] --> OCR[Tesseract fas]
      L --> TBL[Table extractor]
      OCR --> NORM[Persian normalizer]
      TBL --> NORM
      L --> CAP[Image captioner]
      NORM --> CH[Chunker]
      CAP --> CH
    end

    ENG --> L
    CH --> EMB[Hakim / BGE-M3 + CLIP]
    EMB --> VS[(Chroma or Qdrant)]

    subgraph Query
      QP[Query processor] --> HR[Hybrid retriever: dense + BM25]
      HR --> RR[Reranker]
      RR --> CB[Context builder]
      CB --> G[Groq LLM]
      G --> GR[Citation + refusal guardrails]
    end

    ENG --> QP
    VS --> HR
    GR --> UI
```

More detail: [`docs/architecture.md`](docs/architecture.md).

## Features

- Persian normalization: Arabic→Persian Yeh/Kaf/Heh, Alef/Hamza, three digit systems, `، ؛ ؟`,
  whitespace, optional diacritic removal, configurable ZWNJ (نیم‌فاصله) handling.
- PDFs with a text layer **and** scanned pages (automatic OCR fallback per page).
- Tables extracted as Markdown chunks; figures extracted and thumbnailed.
- Hybrid retrieval (dense + BM25), reranking, optional document filtering.
- Grounded answers with `[file, page N]` citations, refusal on insufficient evidence.
- Fully Persian **RTL** Streamlit UI (Vazirmatn font) with upload, chat, index status and evaluation pages.
- FastAPI backend; the UI falls back to **local mode** if the API is not running.
- Evaluation: Recall@1/3/5, Precision@5, MRR@5, nDCG@5, faithfulness, answer relevancy, citation
  accuracy, refusal accuracy, latency, Groq tokens. 40-question Persian golden set. RAGAS optional.
- Groq retries with exponential backoff; the API key is never logged or returned.

## Tech stack

Python 3.11+ · uv · Streamlit · FastAPI · Groq (`openai/gpt-oss-20b` by default) ·
sentence-transformers (MCINext/Hakim, BAAI/bge-m3 fallback) · CLIP · Chroma / Qdrant ·
PyMuPDF · Tesseract (`fas`) · Pillow · Pydantic / pydantic-settings · pytest · Ruff · Docker Compose (optional).

## Folder structure

```text
farsi-multimodal-rag/
├── app/            Streamlit UI (Home.py, pages/, components/, .streamlit/, assets/)
├── api/            FastAPI app (main.py, routes/, schemas/)
├── src/farsi_rag/  Core library
│   ├── ingestion/  loaders, OCR, normalizer, tables, captions, chunker, pipeline
│   ├── embeddings/ Hakim, BGE-M3, CLIP, factory (with fallback)
│   ├── indexing/   VectorStore interface, Chroma, Qdrant, indexer
│   ├── retrieval/  query processor, dense, hybrid (BM25), reranker, retriever
│   ├── generation/ Groq client, context builder, citations, guardrails, prompts/
│   ├── evaluation/ golden dataset, metrics, RAGAS wrapper, runner
│   ├── workers/    in-process job queue
│   ├── observability/ tracing, metrics, feedback
│   ├── engine.py   RagEngine facade (used by API, UI local mode, scripts)
│   └── client.py   Service layer: ApiClient / LocalClient
├── data/           raw/ interim/ processed/ vector_db/ eval/   (git-ignored except the golden set)
├── tests/          unit/, integration/, fixtures/
├── scripts/        ingest, run_api, run_app, run_evaluation, reindex, reset_database, ...
├── notebooks/      six exploration notebooks
├── infra/          Dockerfiles, Qdrant config
└── docs/           architecture, preprocessing, retrieval, evaluation, deployment
```

## Installation (local, no Docker)

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), Tesseract with Persian data (below).

```bash
git clone <your-repo-url> farsi-multimodal-rag && cd farsi-multimodal-rag
cp .env.example .env          # then put your Groq key in .env
uv sync                       # creates .venv and installs everything from uv.lock
```

The first run downloads the embedding models from Hugging Face (BGE-M3 ≈ 2 GB, CLIP ≈ 600 MB).
Set `HF_HOME` to choose where they are cached.

### Get a Groq API key

1. Create a free account at <https://console.groq.com>.
2. Open **API Keys → Create API Key**.
3. Put it in `.env`: `GROQ_API_KEY=gsk_...` (the file is git-ignored). Change `GROQ_MODEL` to use another model.

### Install Tesseract Persian (`fas`) support

| OS | Command |
|----|---------|
| Debian/Ubuntu | `sudo apt install tesseract-ocr tesseract-ocr-fas` |
| macOS (Homebrew) | `brew install tesseract tesseract-lang` |
| Windows | Install from [UB-Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki), tick **Persian** under additional languages, add to `PATH` |
| Manual | Download `fas.traineddata` from [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) into your `tessdata` folder (or set `TESSDATA_PREFIX`) |

Verify with `tesseract --list-langs` (must list `fas`). Without it, text-layer PDFs still work; scanned pages are
indexed with an empty text layer and the UI shows a warning.

## Running

```bash
make ingest FILES="path/to/report.pdf scans/page1.png"   # CLI ingestion (or use the UI)
make api                                                  # FastAPI  → http://localhost:8000/docs
make app                                                  # Streamlit → http://localhost:8501
make test                                                 # pytest
make lint                                                 # ruff
make eval                                                 # evaluation (needs GROQ_API_KEY for generation metrics)
uv run python scripts/run_evaluation.py --skip-generation # retrieval metrics only, no Groq calls
make reset                                                # wipe vectors + generated artifacts
```

`make app` works with or without the API: if `/api/health` answers, the UI uses it; otherwise it
runs the pipeline in-process (local mode). The active mode is shown in the sidebar.

### API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/documents/upload` | Upload PDF/PNG/JPG, starts ingestion job |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{id}` | Delete a document and its vectors |
| POST | `/api/query` | Persian question → answer, citations, chunks, images, latency, model |
| GET | `/api/health` | App, vector DB, embedding model, Groq, OCR status |
| GET/POST/DELETE | `/api/index/stats`, `/api/index/rebuild`, `/api/index` | Index management |
| POST/GET | `/api/evaluation/run`, `/api/evaluation/results` | Evaluation |

## Example Persian questions

The repo ships a small demo corpus (`data/eval/demo_corpus/report.pdf`). Ingest it and try:

- `دقت مدل حکیم در آزمون نهایی چقدر بوده است؟`
- `طبق جدول ۱ زمان پاسخ مدل پایه چند میلی‌ثانیه است؟`
- `مجموعه‌داده شامل چند سند است و در چه سالی گردآوری شد؟`
- `پایتخت فرانسه کجاست؟` → must refuse (not in the documents)

## Evaluation

```bash
uv run python scripts/run_evaluation.py            # retrieval + generation
uv run python scripts/run_evaluation.py --skip-generation
```

Results are written to `data/eval/results/` (CSV + JSON) and shown on the **ارزیابی** page.
Fill the table below with your own run:

| Metric | Value |
|--------|-------|
| Recall@1 / @3 / @5 | _run to fill_ |
| Precision@5 | _run to fill_ |
| MRR@5 / nDCG@5 | _run to fill_ |
| Faithfulness | _run to fill_ |
| Answer relevancy | _run to fill_ |
| Citation accuracy | _run to fill_ |
| Refusal accuracy | _run to fill_ |
| Avg latency / tokens per query | _run to fill_ |

Details and metric definitions: [`docs/evaluation.md`](docs/evaluation.md).

## Configuration

All tunables are environment variables (see `.env.example`; extra optional ones are defined in
`src/farsi_rag/settings.py`, e.g. `ZWNJ_MODE`, `REMOVE_DIACRITICS`, `HYBRID_ALPHA`, `MIN_RELEVANCE`,
`ENABLE_IMAGE_EMBEDDINGS`, `MAX_UPLOAD_MB`, `API_AUTH_KEY` / `API_CORS_ORIGINS` for the API, `EMBEDDING_BACKEND=hash` for an offline test embedder).

**Security notes:** `EMBEDDING_TRUST_REMOTE_CODE` is `false` by default (models that ship custom code, such as a locally hosted Hakim, are skipped and the BGE-M3 fallback is used unless you opt in after auditing the repo). Set `API_AUTH_KEY` to require an `X-API-Key` header on every API route except `/api/health`; the Streamlit client sends it automatically. Uploaded file names are sanitized and HTML-escaped in the UI.

## Limitations

- **MCINext/Hakim**: the Hugging Face repo currently ships only a README and documents a hosted
  API; if it cannot be loaded locally the factory automatically falls back to `BAAI/bge-m3`
  (logged as a warning).
- **Image understanding is indirect.** Groq's default model is text-only, so images are retrieved via
  OCR text, nearby figure captions and CLIP; CLIP is weak on Persian text queries.
- OCR quality depends on scan quality; Tesseract `fas` struggles with low-resolution or handwritten text.
- Some Persian PDFs use legacy fonts with broken text layers; these need OCR instead.
- Table extraction relies on ruled tables; borderless tables may be flattened to text.
- Hybrid fusion weights and the relevance threshold should be calibrated on your own corpus using the evaluation page.
- The streamed text in the chat is replaced by the validated answer once citations are checked,
  so an answer that fails validation never stays on screen.

## Future improvements

- Vision-language captioning (Groq vision models or a local VLM) for charts.
- Cross-encoder reranker (e.g. `bge-reranker-v2-m3`) and query rewriting evaluation.
- Docling as an alternative PDF parser for complex layouts.
- Persistent background workers (Celery/RQ) and authentication for multi-user use.
- RAGAS runs in CI and a regression gate on the golden set.

## License

Code: MIT (add a `LICENSE` file). Vazirmatn font: SIL OFL 1.1 (`app/assets/Vazirmatn-OFL.txt`).
