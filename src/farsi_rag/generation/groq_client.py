"""Groq chat client with retry + exponential backoff. Never logs the API key."""

from __future__ import annotations

import random
import time
from collections.abc import Iterator
from dataclasses import dataclass

from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


class GenerationError(RuntimeError):
    """Base error for generation failures. ``message_fa`` is safe to show to users."""

    def __init__(self, message: str, message_fa: str, status: int = 500) -> None:
        super().__init__(message)
        self.message_fa = message_fa
        self.status = status


class MissingApiKeyError(GenerationError):
    """GROQ_API_KEY is not configured."""

    def __init__(self) -> None:
        super().__init__(
            "GROQ_API_KEY is not set",
            "کلید API سرویس Groq تنظیم نشده است. مقدار GROQ_API_KEY را در فایل .env قرار دهید.",
            status=503,
        )


class RateLimitedError(GenerationError):
    """Groq rate limit persisted after retries."""

    def __init__(self) -> None:
        super().__init__(
            "Groq rate limit exceeded",
            "سقف تعداد درخواست‌های Groq پر شده است. لطفاً کمی صبر کنید و دوباره تلاش کنید.",
            status=429,
        )


@dataclass
class LLMResponse:
    """Chat completion result."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class GroqClient:
    """Thin wrapper around the Groq SDK."""

    def __init__(self, settings: Settings | None = None, sleep=time.sleep) -> None:  # noqa: ANN001
        self.settings = settings or get_settings()
        self._client = None
        self._sleep = sleep

    @property
    def model(self) -> str:
        return self.settings.groq_model

    def _get(self):  # noqa: ANN202
        if not self.settings.groq_configured:
            raise MissingApiKeyError
        if self._client is None:
            from groq import Groq

            # max_retries=0: retries are handled (once, with backoff) in _with_retry; leaving the
            # SDK default would multiply attempts. The timeout bounds each single request.
            self._client = Groq(
                api_key=self.settings.groq_api_key.get_secret_value(),
                max_retries=0,
                timeout=self.settings.groq_timeout_s,
            )
        return self._client

    def _kwargs(self, messages: list[dict[str, str]], **extra: object) -> dict:
        kw: dict = {
            "model": self.settings.groq_model,
            "messages": messages,
            "temperature": self.settings.groq_temperature,
            "max_completion_tokens": self.settings.groq_max_tokens,
        }
        if "gpt-oss" in self.settings.groq_model:
            kw["reasoning_effort"] = self.settings.groq_reasoning_effort
        kw.update(extra)
        return kw

    def _with_retry(self, fn):  # noqa: ANN001, ANN202
        import groq

        retryable = (groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError)
        attempts = max(1, self.settings.groq_max_retries)
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except retryable as exc:
                if attempt == attempts:
                    logger.error("Groq failed after %d attempts: %s", attempts, type(exc).__name__)
                    if isinstance(exc, groq.RateLimitError):
                        raise RateLimitedError from exc
                    raise GenerationError(
                        str(type(exc).__name__),
                        "ارتباط با سرویس Groq برقرار نشد. اتصال اینترنت و وضعیت سرویس را بررسی کنید.",
                        status=502,
                    ) from exc
                delay = min(30.0, 2 ** (attempt - 1)) + random.uniform(0, 0.5)  # noqa: S311
                delay = max(delay, min(60.0, self._retry_after(exc)))
                logger.warning(
                    "Groq %s; retry %d/%d in %.1fs", type(exc).__name__, attempt, attempts, delay
                )
                self._sleep(delay)
            except groq.AuthenticationError as exc:
                raise GenerationError(
                    "Groq authentication failed",
                    "کلید API نامعتبر است. مقدار GROQ_API_KEY را بررسی کنید.",
                    status=401,
                ) from exc
            except groq.APIStatusError as exc:
                raise GenerationError(
                    f"Groq API error {exc.status_code}",
                    "سرویس Groq خطا برگرداند. دوباره تلاش کنید یا نام مدل را بررسی کنید.",
                    status=502,
                ) from exc
        raise RuntimeError("unreachable")  # pragma: no cover - loop always returns or raises

    @staticmethod
    def _retry_after(exc: Exception) -> float:
        """Seconds requested by the server via the Retry-After header (0 if absent)."""
        try:
            return float(exc.response.headers.get("retry-after", 0))  # type: ignore[attr-defined]
        except (AttributeError, TypeError, ValueError):
            return 0.0

    def chat(self, messages: list[dict[str, str]], **extra: object) -> LLMResponse:
        """Run a chat completion with retries."""
        client = self._get()
        resp = self._with_retry(
            lambda: client.chat.completions.create(**self._kwargs(messages, **extra))
        )
        usage = getattr(resp, "usage", None)
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if not text:
            logger.warning(
                "empty completion (finish_reason=%s)", getattr(choice, "finish_reason", "")
            )
            raise GenerationError(
                "empty completion",
                "مدل پاسخ خالی برگرداند (احتمالاً سقف توکن کم است). دوباره تلاش کنید.",
                status=502,
            )
        return LLMResponse(
            text=text,
            model=self.settings.groq_model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )

    def stream(
        self, messages: list[dict[str, str]], **extra: object
    ) -> Iterator[str | LLMResponse]:
        """Yield text deltas, then a final LLMResponse with the full text and usage."""
        client = self._get()
        stream = self._with_retry(
            lambda: client.chat.completions.create(**self._kwargs(messages, stream=True, **extra))
        )
        parts: list[str] = []
        usage = None
        try:
            for event in stream:
                if event.choices and event.choices[0].delta.content:
                    piece = event.choices[0].delta.content
                    parts.append(piece)
                    yield piece
                u = getattr(event, "usage", None) or getattr(
                    getattr(event, "x_groq", None), "usage", None
                )
                if u:
                    usage = u
        except Exception as exc:
            import groq

            if isinstance(exc, groq.APIError):  # connection dropped / server error mid-stream
                logger.error("Groq stream interrupted: %s", type(exc).__name__)
                raise GenerationError(
                    type(exc).__name__,
                    "ارتباط با سرویس Groq در میانهٔ پاسخ قطع شد. دوباره تلاش کنید.",
                    status=502,
                ) from exc
            raise
        if not parts:
            raise GenerationError(
                "empty completion",
                "مدل پاسخ خالی برگرداند (احتمالاً سقف توکن کم است). دوباره تلاش کنید.",
                status=502,
            )
        yield LLMResponse(
            text="".join(parts).strip(),
            model=self.settings.groq_model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )
