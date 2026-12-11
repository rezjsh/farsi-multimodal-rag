"""Optional RAGAS evaluation. Skipped gracefully when RAGAS or its deps are missing.

Install with ``uv sync --extra ragas`` and ``uv pip install langchain-groq langchain-huggingface``.
The local metrics in ``generation_metrics`` always run regardless.
"""

from __future__ import annotations

from typing import Any

from farsi_rag.logging import get_logger
from farsi_rag.settings import Settings, get_settings

logger = get_logger(__name__)


def ragas_available() -> bool:
    """True if ragas and the LangChain wrappers can be imported."""
    try:
        import datasets  # noqa: F401
        import langchain_groq  # noqa: F401
        import ragas  # noqa: F401

        return True
    except ImportError:
        return False


def run_ragas(
    rows: list[dict[str, Any]], settings: Settings | None = None
) -> dict[str, float] | None:
    """Compute RAGAS faithfulness / answer_relevancy. Returns None when unavailable.

    ``rows`` need keys: question, answer, contexts (list[str]), ground_truth.
    """
    settings = settings or get_settings()
    if not ragas_available() or not settings.groq_configured:
        logger.info("RAGAS skipped (not installed or GROQ_API_KEY missing)")
        return None
    try:
        from datasets import Dataset
        from langchain_groq import ChatGroq
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, faithfulness

        llm = ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key.get_secret_value())
        ds = Dataset.from_list(rows)
        result = evaluate(ds, metrics=[faithfulness, answer_relevancy], llm=llm)
        return {k: float(v) for k, v in result._repr_dict.items()}  # noqa: SLF001
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAGAS evaluation failed: %s", exc)
        return None
