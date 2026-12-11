# Deployment

Docker is optional; the app runs locally with `uv` (see the README).

## Docker Compose

```bash
cp .env.example .env            # set GROQ_API_KEY
docker compose up --build       # API :8000 + UI :8501, Chroma storage under ./data
```

- `infra/docker/api.Dockerfile` and `infra/docker/app.Dockerfile` install Tesseract with Persian (`tesseract-ocr-fas`) and use CPU-only PyTorch wheels.
- `./data` is mounted into both containers so the UI can read image thumbnails the API wrote.
- Model downloads are cached in the `hf_cache` volume (`HF_HOME=/models`).
- The root `Dockerfile` builds an all-in-one image (API + UI in one container) for simple hosting.

## Qdrant

```bash
VECTOR_DB=qdrant docker compose --profile qdrant up --build
```

The `qdrant` service is only started with the `qdrant` profile; `QDRANT_URL` is set to `http://qdrant:6333` for the API. Settings: `infra/qdrant/config.yaml`. After switching stores, run `uv run python scripts/reindex.py` to re-embed the chunks kept under `data/processed/chunks` into the new store (no re-OCR needed).

## Configuration

Everything is configured through environment variables (see `.env.example`). Never commit `.env`.
Behind a reverse proxy, run Streamlit with `--server.enableCORS=false` as needed and keep the API private if you do not need external access.

## Production notes

- Ingestion uses an in-process thread queue; for multi-user load move it to Celery/RQ.
- The API has no authentication; put it behind a gateway before exposing it.
- First start downloads models (~2.6 GB); pre-warm the `hf_cache` volume in CI/CD.
- Groq free-tier rate limits are handled with exponential backoff; a persistent 429 surfaces as a Persian error message.
