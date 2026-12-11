"""Evaluation endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_engine
from api.schemas.requests import EvaluationRequest
from farsi_rag.engine import RagEngine
from farsi_rag.evaluation.run_evaluation import latest_results, run_evaluation

router = APIRouter(tags=["evaluation"])


@router.post("/evaluation/run")
def run(req: EvaluationRequest, engine: RagEngine = Depends(get_engine)) -> dict[str, Any]:
    """Run retrieval (+generation) evaluation on the golden dataset."""
    dataset_path = None
    if req.dataset_path:  # only datasets inside data/ may be read (no path traversal)
        root = engine.settings.data_path.resolve()
        dataset_path = (root / req.dataset_path).resolve()
        if root not in dataset_path.parents or dataset_path.suffix.lower() != ".jsonl":
            raise HTTPException(status_code=400, detail="مسیر مجموعهٔ داده نامعتبر است.")
    try:
        report = run_evaluation(
            engine,
            dataset_path=dataset_path,
            skip_generation=req.skip_generation,
            limit=req.limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="مجموعهٔ داده ارزیابی یافت نشد.") from exc
    return report.to_dict()


@router.get("/evaluation/results")
def results(engine: RagEngine = Depends(get_engine)) -> dict[str, Any]:
    """Most recent saved evaluation report."""
    data = latest_results(engine.settings)
    if data is None:
        raise HTTPException(status_code=404, detail="هنوز ارزیابی‌ای اجرا نشده است.")
    return data
