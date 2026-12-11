"""Request models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    """A previous chat message used for query rewriting."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class QueryRequest(BaseModel):
    """Body of POST /api/query."""

    question: str = Field(min_length=1, max_length=2000, description="Persian question")
    document_ids: list[str] | None = None
    history: list[ChatTurn] | None = Field(default=None, max_length=20)


class FeedbackRequest(BaseModel):
    """Body of POST /api/feedback."""

    question: str = Field(max_length=2000)
    answer: str = Field(max_length=8000)
    rating: Literal["up", "down"]
    comment: str = ""


class EvaluationRequest(BaseModel):
    """Body of POST /api/evaluation/run."""

    dataset_path: str | None = Field(
        default=None, description="JSONL path relative to the data/ folder (default: golden set)"
    )
    skip_generation: bool = False
    limit: int | None = Field(default=None, ge=1)
