"""POST /api/query and POST /api/feedback."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_engine, get_feedback
from api.schemas.requests import FeedbackRequest, QueryRequest
from api.schemas.responses import QueryResponse
from farsi_rag.engine import RagEngine
from farsi_rag.observability.feedback import FeedbackStore

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, engine: RagEngine = Depends(get_engine)) -> QueryResponse:
    """Answer a Persian question with citations, retrieved chunks and images."""
    history = [t.model_dump() for t in req.history] if req.history else None
    answer = engine.query(req.question, req.document_ids, history)
    return QueryResponse.from_answer(answer)


@router.post("/feedback")
def feedback(req: FeedbackRequest, store: FeedbackStore = Depends(get_feedback)) -> dict[str, bool]:
    """Store thumbs-up/down feedback."""
    store.add(req.question, req.answer, req.rating, req.comment)
    return {"ok": True}
