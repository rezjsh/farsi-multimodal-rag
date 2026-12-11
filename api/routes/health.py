"""GET /api/health."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_engine
from api.schemas.responses import HealthResponse
from farsi_rag.engine import RagEngine

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(engine: RagEngine = Depends(get_engine)) -> HealthResponse:
    """App, vector DB, embedding model and Groq configuration status."""
    return HealthResponse(**engine.health())
