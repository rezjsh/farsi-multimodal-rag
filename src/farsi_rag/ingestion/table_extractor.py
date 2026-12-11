"""Table extraction from PDF pages (PyMuPDF ``find_tables``)."""

from __future__ import annotations

from typing import Any

from farsi_rag.logging import get_logger

logger = get_logger(__name__)


def rows_to_markdown(rows: list[list[Any]]) -> str:
    """Render a list of rows as a Markdown table (first row = header)."""
    cleaned = [
        [("" if c is None else str(c)).replace("\n", " ").replace("|", "\\|").strip() for c in r]
        for r in rows
    ]
    cleaned = [r for r in cleaned if any(r)]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]
    header, body = cleaned[0], cleaned[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * width) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def extract_tables(page: Any) -> list[str]:
    """Return Markdown tables found on a PyMuPDF page (empty list on failure)."""
    try:
        finder = page.find_tables()
    except Exception as exc:  # noqa: BLE001
        logger.debug("find_tables failed on page %s: %s", getattr(page, "number", "?"), exc)
        return []
    out: list[str] = []
    for table in getattr(finder, "tables", []):
        try:
            md = rows_to_markdown(table.extract())
        except Exception as exc:  # noqa: BLE001
            logger.debug("table extract failed: %s", exc)
            continue
        if md and md.count("\n") >= 2:
            out.append(md)
    return out


def split_table(markdown: str, max_chars: int) -> list[str]:
    """Split a long Markdown table by rows, repeating the header in each part."""
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.split("\n")
    header, rows = lines[:2], lines[2:]
    parts: list[str] = []
    current: list[str] = []
    size = sum(len(h) for h in header)
    for row in rows:
        if current and size + len(row) > max_chars:
            parts.append("\n".join(header + current))
            current, size = [], sum(len(h) for h in header)
        current.append(row)
        size += len(row) + 1
    if current:
        parts.append("\n".join(header + current))
    return parts
