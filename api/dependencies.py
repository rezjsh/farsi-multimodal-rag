"""FastAPI dependencies (singletons, overridable in tests)."""

from __future__ import annotations

import hmac
from functools import lru_cache

from fastapi import Header, HTTPException

from farsi_rag.engine import RagEngine
from farsi_rag.observability.feedback import FeedbackStore
from farsi_rag.settings import get_settings
from farsi_rag.workers.queue import JobQueue


@lru_cache
def get_engine() -> RagEngine:
    """Process-wide RagEngine (models load lazily / in the warm-up thread)."""
    return RagEngine()


@lru_cache
def get_queue() -> JobQueue:
    """Process-wide ingestion queue."""
    return JobQueue(max_workers=1)


@lru_cache
def get_feedback() -> FeedbackStore:
    """Feedback log."""
    return FeedbackStore()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce the optional shared secret (``API_AUTH_KEY``); a no-op when it is not set."""
    expected = get_settings().api_auth_key.get_secret_value()
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="کلید دسترسی API نامعتبر است.")
