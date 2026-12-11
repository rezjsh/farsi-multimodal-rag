"""FastAPI application entrypoint: ``uvicorn api.main:app``."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.dependencies import get_engine, require_api_key
from api.routes import documents, evaluation, health, query
from farsi_rag.generation.groq_client import GenerationError
from farsi_rag.logging import get_logger
from farsi_rag.settings import get_settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load models in the background so the server (and /api/health) is up immediately."""

    def warm() -> None:
        try:
            get_engine().warm_up()
        except Exception:  # noqa: BLE001
            logger.exception("warm-up failed; models will be retried on first request")

    threading.Thread(target=warm, name="warm-up", daemon=True).start()
    yield


app = FastAPI(
    title="Farsi Multimodal RAG API",
    version="0.1.0",
    description="Upload Persian PDFs/images, ask questions in Persian, get cited answers.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
protected = [Depends(require_api_key)]
for r in (documents.router, query.router, evaluation.router):
    app.include_router(r, prefix="/api", dependencies=protected)
app.include_router(health.router, prefix="/api")  # open: used by container health checks


@app.exception_handler(GenerationError)
async def generation_error_handler(_: Request, exc: GenerationError) -> JSONResponse:
    """Map generation failures to Persian user-facing messages (never leaks secrets)."""
    return JSONResponse(status_code=exc.status, content={"detail": exc.message_fa})


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500, content={"detail": "خطای داخلی سرور. لاگ‌ها را بررسی کنید."}
    )
