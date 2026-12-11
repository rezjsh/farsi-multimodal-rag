"""Golden dataset schema and JSONL IO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

QuestionType = Literal[
    "text", "table", "image", "multi_hop", "spelling_variant", "zwnj", "unanswerable"
]


class GoldenExample(BaseModel):
    """One evaluation question."""

    id: str
    question: str
    ground_truth: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_image_ids: list[str] = Field(default_factory=list)
    expected_citations: list[str] = Field(default_factory=list)
    should_answer: bool = True
    question_type: QuestionType = "text"

    @property
    def relevant_ids(self) -> set[str]:
        """Chunk and image ids that count as relevant for retrieval metrics."""
        return set(self.relevant_chunk_ids) | set(self.relevant_image_ids)


def load_golden_dataset(path: str | Path) -> list[GoldenExample]:
    """Load examples from a JSONL file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    out: list[GoldenExample] = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(GoldenExample(**json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{p}:{n}: invalid golden example: {exc}") from exc
    return out


def save_golden_dataset(examples: list[GoldenExample], path: str | Path) -> None:
    """Write examples as JSONL (UTF-8, no ASCII escaping)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.model_dump(), ensure_ascii=False) + "\n")
