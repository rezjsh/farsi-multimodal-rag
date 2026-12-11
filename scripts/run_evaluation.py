"""Run the evaluation on data/eval/golden_dataset_fa.jsonl and print a metrics table.

uv run python scripts/run_evaluation.py                  # retrieval + generation (needs GROQ_API_KEY)
uv run python scripts/run_evaluation.py --skip-generation
uv run python scripts/run_evaluation.py --ingest-demo    # index data/eval/demo_corpus first
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap

from farsi_rag.engine import RagEngine
from farsi_rag.evaluation.run_evaluation import run_evaluation


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--ingest-demo", action="store_true", help="index the bundled demo report first"
    )
    args = ap.parse_args()

    engine = RagEngine()
    if args.ingest_demo:
        for pdf in sorted((_bootstrap.ROOT / "data" / "eval" / "demo_corpus").glob("*.pdf")):
            print(f"indexing {pdf.name} …")
            engine.ingest(pdf.name, pdf.read_bytes())
    if not engine.list_documents():
        print("No documents indexed. Use --ingest-demo or scripts/ingest.py first.")
        return 1

    report = run_evaluation(engine, args.dataset, args.skip_generation, args.limit)
    print(f"\nEvaluated {int(report.summary['n_examples'])} questions "
          f"(generation {'on' if report.generation_ran else 'off'})\n")  # fmt: skip
    for k, v in report.summary.items():
        if v is not None and k != "n_examples":
            print(f"  {k:<22} {v:8.3f}")
    print(f"\nfailed examples: {len(report.failures)}  (results saved under data/eval/results/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
