"""In-process background job queue (thread pool) with progress tracking."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from farsi_rag.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Job:
    """State of a background job."""

    job_id: str
    status: str = "queued"  # queued | running | done | failed
    stage: str = ""
    progress: float = 0.0
    error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobQueue:
    """Runs callables in a small thread pool and keeps their status."""

    def __init__(self, max_workers: int = 1) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ingest")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, fn: Callable[[Callable[[str, float], None]], dict[str, Any] | None]) -> Job:
        """Submit ``fn(progress_callback)``; returns the Job immediately."""
        job = Job(job_id=uuid.uuid4().hex[:12])
        with self._lock:
            self._jobs[job.job_id] = job
            self._prune()

        def progress(stage: str, value: float) -> None:
            job.stage, job.progress = stage, float(value)

        def run() -> None:
            job.status = "running"
            try:
                job.result = fn(progress) or {}
                job.status, job.progress = "done", 1.0
            except Exception as exc:  # noqa: BLE001
                logger.exception("job %s failed", job.job_id)
                job.status, job.error = "failed", str(exc)

        self._pool.submit(run)
        return job

    def _prune(self, keep: int = 200) -> None:
        """Forget the oldest finished jobs so the registry cannot grow without bound."""
        finished = [j for j in self._jobs.values() if j.status in ("done", "failed")]
        for old in finished[: max(0, len(self._jobs) - keep)]:
            self._jobs.pop(old.job_id, None)

    def get(self, job_id: str) -> Job | None:
        """Look up a job."""
        return self._jobs.get(job_id)
