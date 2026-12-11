"""Lightweight timing/tracing helpers."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from farsi_rag.logging import get_logger

logger = get_logger(__name__)


@contextmanager
def span(name: str, **attrs: object) -> Iterator[dict[str, float]]:
    """Time a block and log its duration. Yields a dict that receives ``elapsed_ms``."""
    info: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed_ms"] = (time.perf_counter() - t0) * 1000
        logger.debug("span %s %.1fms %s", name, info["elapsed_ms"], attrs or "")
