"""Ingest PDFs/images from the command line.

uv run python scripts/ingest.py path/to/report.pdf scans/*.png
make ingest FILES="data/raw/pdfs/*.pdf"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from farsi_rag.engine import RagEngine
from farsi_rag.ingestion.pipeline import SUPPORTED_EXT
from farsi_rag.logging import get_logger

logger = get_logger("scripts.ingest")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="PDF / PNG / JPG files")
    args = ap.parse_args()

    files = [f for f in args.files if f.is_file() and f.suffix.lower() in SUPPORTED_EXT]
    skipped = [f for f in args.files if f not in files]
    for f in skipped:
        logger.warning("skipping %s (missing or unsupported)", f)
    if not files:
        print("No valid files given.", file=sys.stderr)
        return 1

    engine = RagEngine()
    failed = 0
    for f in files:
        try:
            doc = engine.ingest(
                f.name, f.read_bytes(),
                progress=lambda stage, v, n=f.name: print(f"\r{n}: {stage} {v:4.0%}", end="", flush=True),
            )  # fmt: skip
            print(f"\n✔ {doc.file_name}: {doc.page_count} pages, {doc.image_count} images, "
                  f"{doc.table_count} tables, {doc.chunk_count} chunks")  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"\n✘ {f.name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
