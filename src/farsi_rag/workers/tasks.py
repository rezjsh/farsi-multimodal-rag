"""Background tasks."""

from __future__ import annotations

from typing import Any

from farsi_rag.engine import RagEngine
from farsi_rag.workers.queue import Job, JobQueue


def submit_ingestion(queue: JobQueue, engine: RagEngine, file_name: str, content: bytes) -> Job:
    """Queue ingestion of one file; the job result carries the document id."""

    def task(progress) -> dict[str, Any]:  # noqa: ANN001
        doc = engine.ingest(file_name, content, progress)
        return {"document_id": doc.document_id, "chunks": doc.chunk_count}

    return queue.submit(task)
