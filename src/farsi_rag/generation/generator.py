"""RAG answer generation: retrieve -> guard -> Groq -> validate citations."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, Field

from farsi_rag.generation.citation import Citation, build_citations, strip_invalid_tags
from farsi_rag.generation.context_builder import build_context, build_user_message
from farsi_rag.generation.groq_client import GenerationError, GroqClient, LLMResponse
from farsi_rag.generation.guardrails import (
    is_refusal,
    load_prompt,
    refusal_message,
    retrieval_is_sufficient,
)
from farsi_rag.indexing.schemas import RetrievedChunk, RetrievedImage
from farsi_rag.logging import get_logger
from farsi_rag.retrieval.retriever import Retriever
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


class RagAnswer(BaseModel):
    """Final answer returned to UI/API/evaluation."""

    question: str
    answer: str
    refused: bool = False
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    retrieved_images: list[RetrievedImage] = Field(default_factory=list)
    latency_ms: float = 0.0
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryResponse(BaseModel):
    """JSON shape shared by ``POST /api/query`` and the UI's local mode."""

    answer: str
    refused: bool
    citations: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    retrieved_images: list[dict[str, Any]]
    latency_ms: float
    model: str
    total_tokens: int = 0

    @classmethod
    def from_answer(cls, a: RagAnswer) -> QueryResponse:
        """Build the response from a :class:`RagAnswer`."""
        return cls(
            answer=a.answer,
            refused=a.refused,
            citations=[c.model_dump() for c in a.citations],
            retrieved_chunks=[h.model_dump() for h in a.retrieved_chunks],
            retrieved_images=[i.model_dump() for i in a.retrieved_images],
            latency_ms=a.latency_ms,
            model=a.model,
            total_tokens=a.total_tokens,
        )


class AnswerGenerator:
    """Orchestrates retrieval and grounded generation."""

    def __init__(
        self, retriever: Retriever, llm: GroqClient | None = None, settings: Settings | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever
        self.llm = llm or GroqClient(self.settings)

    # -- public ---------------------------------------------------------
    def answer(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> RagAnswer:
        """Answer a question (non-streaming)."""
        final: RagAnswer | None = None
        for kind, payload in self._run(question, document_ids, history, stream=False):
            if kind == "final":
                final = payload  # type: ignore[assignment]
        assert final is not None
        return final

    def stream(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[tuple[str, object]]:
        """Yield ``("delta", str)`` events then ``("final", RagAnswer)``."""
        yield from self._run(question, document_ids, history, stream=True)

    # -- internals ------------------------------------------------------
    def _run(
        self,
        question: str,
        document_ids: list[str] | None,
        history: list[dict[str, str]] | None,
        stream: bool,
    ) -> Iterator[tuple[str, object]]:
        t0 = time.perf_counter()
        search_q = self._rewrite(question, history)
        retrieval = self.retriever.retrieve(search_q, document_ids=document_ids)
        context_hits = retrieval.chunks[: self.settings.rerank_top_k]

        def done(
            text: str, refused: bool, cites: list[Citation], usage: LLMResponse | None
        ) -> RagAnswer:
            return RagAnswer(
                question=question, answer=text, refused=refused, citations=cites,
                retrieved_chunks=retrieval.chunks, retrieved_images=retrieval.images,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                model=self.settings.groq_model,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
            )  # fmt: skip

        if not retrieval_is_sufficient(context_hits, self.settings.min_relevance):
            logger.info("insufficient retrieval; refusing without LLM call")
            text = refusal_message()
            yield "delta", text
            yield "final", done(text, True, [], None)
            return

        messages = [
            {"role": "system", "content": load_prompt("answer_fa.txt")},
            {"role": "user", "content": build_user_message(question, build_context(context_hits))},
        ]
        resp = yield from self._call(messages, stream)
        text, cites, invalid = self._validate(resp.text, context_hits)
        if not is_refusal(text) and not cites:
            logger.warning("answer without valid citations; retrying once")
            fix = messages + [
                {"role": "assistant", "content": resp.text},
                {
                    "role": "user",
                    "content": "پاسخ بدون برچسب ارجاع معتبر بود. همان پاسخ را فقط با برچسب‌های "
                    "[file_name, page X] از «برچسب ارجاع» منابع بازنویسی کن، یا اگر منابع کافی "
                    "نیستند فقط جملهٔ امتناع را بنویس.",
                },
            ]
            resp2 = self.llm.chat(fix)
            resp = LLMResponse(
                text=resp2.text, model=resp2.model,
                prompt_tokens=resp.prompt_tokens + resp2.prompt_tokens,
                completion_tokens=resp.completion_tokens + resp2.completion_tokens,
                total_tokens=resp.total_tokens + resp2.total_tokens,
            )  # fmt: skip
            text, cites, invalid = self._validate(resp.text, context_hits)

        if is_refusal(text):
            yield "final", done(refusal_message(), True, [], resp)
        elif not cites:
            logger.warning("no valid citations after retry; refusing")
            yield "final", done(refusal_message(), True, [], resp)
        else:
            yield "final", done(strip_invalid_tags(text, invalid), False, cites, resp)

    def _call(self, messages: list[dict[str, str]], stream: bool):  # noqa: ANN202
        """Generator-returning helper: yields deltas when streaming, returns LLMResponse."""
        if not stream:
            return self.llm.chat(messages)
            yield  # pragma: no cover - makes this a generator
        resp: LLMResponse | None = None
        for ev in self.llm.stream(messages):
            if isinstance(ev, LLMResponse):
                resp = ev
            else:
                yield "delta", ev
        assert resp is not None
        return resp

    @staticmethod
    def _validate(text: str, hits: list[RetrievedChunk]) -> tuple[str, list[Citation], list]:
        cites, invalid = build_citations(text, hits)
        return text, cites, invalid

    def _rewrite(self, question: str, history: list[dict[str, str]] | None) -> str:
        """Make follow-up questions standalone using recent history (best effort)."""
        if (
            not history
            or not self.settings.groq_configured
            or not self.settings.enable_query_rewrite
        ):
            return question
        recent = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
        try:
            r = self.llm.chat(
                [
                    {"role": "system", "content": load_prompt("query_rewrite_fa.txt")},
                    {"role": "user", "content": f"تاریخچه:\n{recent}\n\nپرسش آخر: {question}"},
                ],
                max_completion_tokens=512,
            )
            return r.text.strip().splitlines()[0] if r.text.strip() else question
        except GenerationError:
            return question
