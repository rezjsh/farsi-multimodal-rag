"""Query metrics persisted as JSONL for dashboards and debugging."""

from __future__ import annotations

import json
import threading
from typing import Any

from farsi_rag.settings import Settings, get_settings


class MetricsRecorder:
    """Appends one JSON line per query (latency, tokens, refusal)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.path = self.settings.processed_dir / "metadata" / "query_log.jsonl"
        self._lock = threading.Lock()

    def record_query(self, answer: Any) -> None:
        """Log a RagAnswer-like object (no question text is stored beyond 200 chars)."""
        row = {
            "q": answer.question[:200],
            "refused": answer.refused,
            "latency_ms": answer.latency_ms,
            "tokens": answer.total_tokens,
            "n_chunks": len(answer.retrieved_chunks),
            "n_citations": len(answer.citations),
            "model": answer.model,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def summary(self) -> dict[str, float]:
        """Aggregate stats over the log."""
        if not self.path.exists():
            return {"queries": 0, "avg_latency_ms": 0.0, "avg_tokens": 0.0, "refusal_rate": 0.0}
        rows = [
            json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line
        ]
        n = len(rows) or 1
        return {
            "queries": len(rows),
            "avg_latency_ms": sum(r["latency_ms"] for r in rows) / n,
            "avg_tokens": sum(r["tokens"] for r in rows) / n,
            "refusal_rate": sum(1 for r in rows if r["refused"]) / n,
        }
