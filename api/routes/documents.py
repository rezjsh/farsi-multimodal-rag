"""Document upload / listing / deletion, index management and image serving."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from api.dependencies import get_engine, get_queue
from api.schemas.responses import DocumentsResponse, JobOut, StatsResponse, UploadResponse
from farsi_rag.engine import RagEngine
from farsi_rag.ingestion.pipeline import SUPPORTED_EXT
from farsi_rag.workers.queue import JobQueue
from farsi_rag.workers.tasks import submit_ingestion

router = APIRouter(tags=["documents"])


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_documents(
    files: list[UploadFile] = File(...),
    engine: RagEngine = Depends(get_engine),
    queue: JobQueue = Depends(get_queue),
) -> UploadResponse:
    """Accept PDF/image uploads, store raw files, and start background ingestion."""
    jobs: list[JobOut] = []
    rejected: list[dict[str, str]] = []
    max_mb = engine.settings.max_upload_mb
    max_bytes = max_mb * 1024 * 1024
    for f in files:
        name = Path(f.filename or "").name
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXT:
            rejected.append(
                {"file_name": name, "reason": "فرمت فایل پشتیبانی نمی‌شود (PDF, PNG, JPG)."}
            )
            continue
        content = await f.read(max_bytes + 1)  # never buffer more than the limit
        if not content:
            rejected.append({"file_name": name, "reason": "فایل خالی است."})
            continue
        if len(content) > max_bytes:
            rejected.append({"file_name": name, "reason": f"حجم فایل بیش از {max_mb} مگابایت است."})
            continue
        job = submit_ingestion(queue, engine, name, content)
        jobs.append(JobOut(job_id=job.job_id, file_name=name, status=job.status))
    if not jobs and rejected:
        raise HTTPException(status_code=400, detail=rejected)
    return UploadResponse(jobs=jobs, rejected=rejected)


@router.get("/documents/jobs/{job_id}", response_model=JobOut)
def job_status(job_id: str, queue: JobQueue = Depends(get_queue)) -> JobOut:
    """Progress of a background ingestion job."""
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="کار موردنظر یافت نشد.")
    return JobOut(**job.to_dict())


@router.get("/documents", response_model=DocumentsResponse)
def list_documents(engine: RagEngine = Depends(get_engine)) -> DocumentsResponse:
    """List indexed documents and metadata."""
    return DocumentsResponse(documents=engine.list_documents())


@router.delete("/documents/{document_id}")
def delete_document(document_id: str, engine: RagEngine = Depends(get_engine)) -> dict[str, bool]:
    """Delete a document's chunks, images and vectors."""
    if not engine.delete_document(document_id):
        raise HTTPException(status_code=404, detail="سند یافت نشد.")
    return {"deleted": True}


@router.get("/index/stats", response_model=StatsResponse)
def index_stats(engine: RagEngine = Depends(get_engine)) -> StatsResponse:
    """Counts of documents, chunks, images and vectors."""
    return StatsResponse(**engine.stats())


@router.post("/index/rebuild")
def rebuild_index(engine: RagEngine = Depends(get_engine)) -> dict[str, int]:
    """Re-embed all stored chunks."""
    return {"chunks": engine.rebuild_index()}


@router.delete("/index")
def clear_index(engine: RagEngine = Depends(get_engine)) -> dict[str, bool]:
    """Clear vectors, records and generated artifacts."""
    engine.clear_database()
    return {"cleared": True}


@router.get("/files/image")
def get_image(path: str = Query(...), engine: RagEngine = Depends(get_engine)) -> FileResponse:
    """Serve an extracted figure or rendered scan page.

    ``path`` is the data-relative path returned in query results. Only files inside the
    generated image folders are served - never raw uploads or anything outside ``data/``.
    """
    settings = engine.settings
    p = settings.from_data_relative(path)
    if not settings.is_served_image(p):
        raise HTTPException(status_code=404, detail="تصویر یافت نشد.")
    return FileResponse(p.resolve())
