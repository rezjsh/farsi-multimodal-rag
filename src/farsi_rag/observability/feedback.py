"""User feedback (thumbs up/down) persisted as JSONL."""

from __future__ import annotations

import json
import threading
from typing import Literal

from farsi_rag.indexing.schemas import utcnow_iso
from farsi_rag.settings import Settings, get_settings


class FeedbackStore:
    """Append-only feedback log."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.path = self.settings.processed_dir / "metadata" / "feedback.jsonl"
        self._lock = threading.Lock()

    def add(
        self, question: str, answer: str, rating: Literal["up", "down"], comment: str = ""
    ) -> None:
        """Store one feedback entry."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": utcnow_iso(), "question": question[:500], "answer": answer[:2000],
            "rating": rating, "comment": comment[:500],
        }  # fmt: skip
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, int]:
        """Counts of up/down votes."""
        up = down = 0
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line:
                    r = json.loads(line)["rating"]
                    up += r == "up"
                    down += r == "down"
        return {"up": up, "down": down}
