"""Service layer used by the Streamlit app.

Two interchangeable backends expose the same methods and return plain dicts:

* :class:`ApiClient`   - talks to the FastAPI backend over HTTP.
* :class:`LocalClient` - calls the Python pipeline (``RagEngine``) in-process, so the UI
  works even when the API server is not running.

:func:`create_client` picks the API when ``/api/health`` answers, otherwise local mode.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any, Protocol

import requests

from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)
ProgressFn = Callable[[str, float], None]


class BackendError(RuntimeError):
    """Raised with a Persian, user-presentable message."""


class RagClient(Protocol):
    """Interface shared by the API and local backends."""

    mode: str

    def health(self) -> dict[str, Any]: ...
    def list_documents(self) -> list[dict[str, Any]]: ...
    def upload(
        self, file_name: str, content: bytes, progress: ProgressFn | None = None
    ) -> dict[str, Any]: ...
    def delete_document(self, document_id: str) -> None: ...
    def query(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]: ...
    def query_stream(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[tuple[str, Any]]: ...
    def stats(self) -> dict[str, Any]: ...
    def rebuild_index(self) -> int: ...
    def clear_database(self) -> None: ...
    def feedback(self, question: str, answer: str, rating: str, comment: str = "") -> None: ...
    def run_evaluation(
        self, skip_generation: bool = False, limit: int | None = None
    ) -> dict[str, Any]: ...
    def latest_evaluation(self) -> dict[str, Any] | None: ...
    def image_bytes(self, path: str) -> bytes | None: ...


# --------------------------------------------------------------------------- local
class LocalClient:
    """Calls :class:`farsi_rag.engine.RagEngine` directly."""

    mode = "local"

    def __init__(self, engine: Any | None = None, settings: Settings | None = None) -> None:
        if engine is None:
            from farsi_rag.engine import RagEngine

            engine = RagEngine(settings or get_settings())
        self.engine = engine

    def health(self) -> dict[str, Any]:
        return self.engine.health()

    def list_documents(self) -> list[dict[str, Any]]:
        return [d.model_dump() for d in self.engine.list_documents()]

    def upload(
        self, file_name: str, content: bytes, progress: ProgressFn | None = None
    ) -> dict[str, Any]:
        return self.engine.ingest(file_name, content, progress).model_dump()

    def delete_document(self, document_id: str) -> None:
        if not self.engine.delete_document(document_id):
            raise BackendError("سند یافت نشد.")

    @staticmethod
    def _answer_dict(answer: Any) -> dict[str, Any]:
        from farsi_rag.generation.generator import QueryResponse  # same shape as the HTTP API

        return QueryResponse.from_answer(answer).model_dump()

    def query(self, question, document_ids=None, history=None):  # noqa: ANN001, ANN201
        return self._answer_dict(self.engine.query(question, document_ids, history))

    def query_stream(self, question, document_ids=None, history=None):  # noqa: ANN001, ANN201
        for kind, payload in self.engine.query_stream(question, document_ids, history):
            yield (kind, self._answer_dict(payload) if kind == "final" else payload)

    def stats(self) -> dict[str, Any]:
        return self.engine.stats()

    def rebuild_index(self) -> int:
        return self.engine.rebuild_index()

    def clear_database(self) -> None:
        self.engine.clear_database()

    def feedback(self, question: str, answer: str, rating: str, comment: str = "") -> None:
        from farsi_rag.observability.feedback import FeedbackStore

        FeedbackStore(self.engine.settings).add(question, answer, rating, comment)  # type: ignore[arg-type]

    def run_evaluation(
        self, skip_generation: bool = False, limit: int | None = None
    ) -> dict[str, Any]:
        from farsi_rag.evaluation.run_evaluation import run_evaluation

        return run_evaluation(self.engine, skip_generation=skip_generation, limit=limit).to_dict()

    def latest_evaluation(self) -> dict[str, Any] | None:
        from farsi_rag.evaluation.run_evaluation import latest_results

        return latest_results(self.engine.settings)

    def image_bytes(self, path: str) -> bytes | None:
        s = self.engine.settings
        p = s.from_data_relative(path)
        return p.read_bytes() if s.is_served_image(p) else None


# --------------------------------------------------------------------------- http
class ApiClient:
    """HTTP client for the FastAPI backend."""

    mode = "api"
    upload_timeout = 3600.0  # seconds to wait for a background ingestion job

    def __init__(self, base_url: str, timeout: float = 120.0, api_key: str = "") -> None:
        self.base = base_url.rstrip("/") + "/api"
        self.timeout = timeout
        self.http = requests.Session()
        if api_key:
            self.http.headers["X-API-Key"] = api_key

    def _req(self, method: str, path: str, **kw: Any) -> Any:
        try:
            r = self.http.request(
                method, self.base + path, timeout=kw.pop("timeout", self.timeout), **kw
            )
        except requests.RequestException as exc:
            raise BackendError("ارتباط با سرور API برقرار نشد. آیا سرور اجرا شده است؟") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):
                detail = "؛ ".join(
                    str(d.get("reason", d)) if isinstance(d, dict) else str(d) for d in detail
                )
            raise BackendError(str(detail))
        return r.json() if r.content else None

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health", timeout=5)

    def list_documents(self) -> list[dict[str, Any]]:
        return self._req("GET", "/documents")["documents"]

    def upload(
        self, file_name: str, content: bytes, progress: ProgressFn | None = None
    ) -> dict[str, Any]:
        data = self._req("POST", "/documents/upload", files=[("files", (file_name, content))])
        job_id = data["jobs"][0]["job_id"]
        deadline = time.monotonic() + self.upload_timeout
        while True:
            if time.monotonic() > deadline:
                raise BackendError("پردازش سند بیش از حد طول کشید.")
            job = self._req("GET", f"/documents/jobs/{job_id}")
            if progress:
                progress(job.get("stage", ""), float(job.get("progress", 0.0)))
            if job["status"] == "done":
                doc_id = job["result"].get("document_id")
                return next(
                    (d for d in self.list_documents() if d["document_id"] == doc_id), job["result"]
                )
            if job["status"] == "failed":
                raise BackendError(job.get("error") or "پردازش سند ناموفق بود.")
            time.sleep(0.7)

    def delete_document(self, document_id: str) -> None:
        self._req("DELETE", f"/documents/{document_id}")

    def query(self, question, document_ids=None, history=None):  # noqa: ANN001, ANN201
        return self._req("POST", "/query", json={
            "question": question, "document_ids": document_ids, "history": history,
        })  # fmt: skip

    def query_stream(self, question, document_ids=None, history=None):  # noqa: ANN001, ANN201
        yield ("final", self.query(question, document_ids, history))

    def stats(self) -> dict[str, Any]:
        return self._req("GET", "/index/stats")

    def rebuild_index(self) -> int:
        return int(self._req("POST", "/index/rebuild", timeout=900)["chunks"])

    def clear_database(self) -> None:
        self._req("DELETE", "/index")

    def feedback(self, question: str, answer: str, rating: str, comment: str = "") -> None:
        self._req("POST", "/feedback", json={
            "question": question, "answer": answer, "rating": rating, "comment": comment,
        })  # fmt: skip

    def run_evaluation(
        self, skip_generation: bool = False, limit: int | None = None
    ) -> dict[str, Any]:
        return self._req("POST", "/evaluation/run", timeout=1800,
                         json={"skip_generation": skip_generation, "limit": limit})  # fmt: skip

    def latest_evaluation(self) -> dict[str, Any] | None:
        try:
            return self._req("GET", "/evaluation/results")
        except BackendError:
            return None

    def image_bytes(self, path: str) -> bytes | None:
        try:
            r = self.http.get(self.base + "/files/image", params={"path": path}, timeout=30)
        except requests.RequestException:
            return None
        return r.content if r.status_code == 200 else None


def create_client(settings: Settings | None = None, prefer: str = "auto") -> RagClient:
    """Return an API client when the backend answers, otherwise a local-mode client.

    ``prefer`` may be ``"auto"``, ``"api"`` or ``"local"``.
    """
    settings = settings or get_settings()
    if prefer != "local":
        api = ApiClient(settings.api_url, api_key=settings.api_auth_key.get_secret_value())
        try:
            api.health()
            logger.info("using API backend at %s", settings.api_url)
            return api
        except BackendError:
            if prefer == "api":
                raise
            logger.info("API not reachable at %s; using local mode", settings.api_url)
    return LocalClient(settings=settings)
