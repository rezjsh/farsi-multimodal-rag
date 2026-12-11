"""Run retrieval + generation evaluation over the golden dataset."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from farsi_rag.engine import RagEngine
from farsi_rag.evaluation.generation_metrics import (
    answer_relevancy,
    citation_accuracy,
    faithfulness,
    token_f1,
)
from farsi_rag.evaluation.golden_dataset import GoldenExample, load_golden_dataset
from farsi_rag.evaluation.persian_quality import persian_quality
from farsi_rag.evaluation.retrieval_metrics import retrieval_scores
from farsi_rag.generation.groq_client import GenerationError
from farsi_rag.generation.guardrails import refusal_message
from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings

logger = get_logger(__name__)

RETRIEVAL_KEYS = ["recall@1", "recall@3", "recall@5", "precision@5", "mrr@5", "ndcg@5"]


@dataclass
class EvaluationReport:
    """Summary metrics, per-example rows and failures."""

    summary: dict[str, float | None]
    by_type: dict[str, dict[str, float]]
    rows: list[dict[str, Any]]
    config: dict[str, Any] = field(default_factory=dict)
    generation_ran: bool = False

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if r.get("failed")]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def to_csv(self, path: str | Path) -> None:
        """Export per-example results as UTF-8 (with BOM for Excel) CSV."""
        self.to_dataframe().to_csv(path, index=False, encoding="utf-8-sig")

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary, "by_type": self.by_type, "rows": self.rows,
            "config": self.config, "generation_ran": self.generation_ran,
        }  # fmt: skip


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _evaluate_example(engine: RagEngine, ex: GoldenExample, generate: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": ex.id, "question": ex.question, "question_type": ex.question_type,
        "should_answer": ex.should_answer, "ground_truth": ex.ground_truth,
        "generated_answer": "", "refused": None, "retrieved_ids": [],
        "relevant_ids": sorted(ex.relevant_ids), "retrieved_context": "",
        "latency_ms": 0.0, "tokens": 0, "failed": False, "failure_reason": "",
    }  # fmt: skip
    t0 = time.perf_counter()
    if generate:
        try:
            ans = engine.generator.answer(ex.question)
        except GenerationError as exc:
            row.update(failed=True, failure_reason=f"generation error: {exc}")
            return row
        chunks = ans.retrieved_chunks
        row.update(
            generated_answer=ans.answer, refused=ans.refused, latency_ms=ans.latency_ms,
            tokens=ans.total_tokens,
        )  # fmt: skip
    else:
        res = engine.retriever.retrieve(ex.question)
        chunks = res.chunks
        row["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    ids = [h.chunk.chunk_id for h in chunks]
    row["retrieved_ids"] = ids
    row["retrieved_context"] = "\n---\n".join(
        f"[{h.chunk.file_name}, page {h.chunk.page}] {h.chunk.text}" for h in chunks
    )
    if ex.should_answer and ex.relevant_ids:
        row.update(retrieval_scores(ids, ex.relevant_ids))
        if row["recall@5"] == 0:
            row.update(failed=True, failure_reason="relevant chunk not retrieved")

    if generate:
        context = "\n".join(h.chunk.text for h in chunks[: engine.settings.rerank_top_k])
        row.update(persian_quality(row["generated_answer"]))
        if ex.should_answer:
            row["faithfulness"] = faithfulness(row["generated_answer"], context)
            row["answer_relevancy"] = answer_relevancy(
                ex.question, row["generated_answer"], engine.text_embedder.embed_query
            )
            row["answer_f1"] = token_f1(row["generated_answer"], ex.ground_truth)
            row.update(citation_accuracy(row["generated_answer"], ex.expected_citations))
            if row["refused"]:
                row.update(failed=True, failure_reason="refused an answerable question")
            elif row["citation_accuracy"] == 0 and ex.expected_citations:
                row.update(failed=True, failure_reason="citation mismatch")
        else:
            row["refusal_correct"] = bool(row["refused"])
            if not row["refused"]:
                row.update(failed=True, failure_reason="answered an unanswerable question")
    return row


def _summarize(rows: list[dict[str, Any]], generate: bool) -> dict[str, float | None]:
    def avg(key: str, subset: list[dict[str, Any]] | None = None) -> float | None:
        vals = [r[key] for r in (subset if subset is not None else rows) if r.get(key) is not None]
        return _mean(vals)

    summary: dict[str, float | None] = {k: avg(k) for k in RETRIEVAL_KEYS}
    summary["avg_latency_ms"] = avg("latency_ms")
    summary["n_examples"] = float(len(rows))
    if generate:
        for k in ("faithfulness", "answer_relevancy", "answer_f1", "citation_accuracy",
                  "citation_precision", "citation_recall", "persian_ratio", "arabic_variant_free"):  # fmt: skip
            summary[k] = avg(k)
        unans = [r for r in rows if not r["should_answer"]]
        ans = [r for r in rows if r["should_answer"]]
        summary["refusal_accuracy"] = (
            _mean([1.0 if r.get("refusal_correct") else 0.0 for r in unans]) if unans else None
        )
        summary["false_refusal_rate"] = (
            _mean([1.0 if r.get("refused") else 0.0 for r in ans]) if ans else None
        )
        tokens = [r["tokens"] for r in rows if r["tokens"]]
        summary["avg_groq_tokens"] = _mean(tokens)
    return summary


def run_evaluation(
    engine: RagEngine,
    dataset_path: str | Path | None = None,
    skip_generation: bool = False,
    limit: int | None = None,
    save: bool = True,
    progress: Any = None,
) -> EvaluationReport:
    """Evaluate the engine on the golden dataset.

    Generation is skipped automatically when GROQ_API_KEY is missing, so retrieval metrics
    always work offline.
    """
    settings = engine.settings
    path = Path(dataset_path) if dataset_path else settings.resolve(settings.eval_dataset_path)
    examples = load_golden_dataset(path)
    if limit:
        examples = examples[:limit]
    generate = (not skip_generation) and settings.groq_configured
    if not skip_generation and not settings.groq_configured:
        logger.warning("GROQ_API_KEY missing: running retrieval-only evaluation")

    rows: list[dict[str, Any]] = []
    for i, ex in enumerate(examples, start=1):
        rows.append(_evaluate_example(engine, ex, generate))
        if progress:
            progress(i / len(examples))

    by_type: dict[str, dict[str, float]] = {}
    for qtype in sorted({r["question_type"] for r in rows}):
        sub = [r for r in rows if r["question_type"] == qtype]
        entry: dict[str, float] = {"n": float(len(sub))}
        for k in ("recall@5", "mrr@5", "faithfulness", "citation_accuracy"):
            vals = [r[k] for r in sub if r.get(k) is not None]
            if vals:
                entry[k] = sum(vals) / len(vals)
        by_type[qtype] = entry

    report = EvaluationReport(
        summary=_summarize(rows, generate), by_type=by_type, rows=rows, generation_ran=generate,
        config={
            "embedding_model": engine.text_embedder.name, "vector_db": engine.store.name,
            "groq_model": settings.groq_model if generate else None,
            "top_k": settings.top_k, "chunk_size": settings.chunk_size,
            "dataset": str(path), "refusal_text": refusal_message(),
        },
    )  # fmt: skip
    if save:
        _save(report, settings)
    return report


def _save(report: EvaluationReport, settings: Settings) -> None:
    out_dir = settings.data_path / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out_dir / f"eval_{stamp}.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report.to_csv(out_dir / f"eval_{stamp}.csv")


def latest_results(settings: Settings) -> dict[str, Any] | None:
    """Most recent saved report as a dict, or None."""
    out_dir = settings.data_path / "eval" / "results"
    files = sorted(out_dir.glob("eval_*.json")) if out_dir.exists() else []
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None
