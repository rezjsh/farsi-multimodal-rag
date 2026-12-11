"""Delete all vectors, document records and generated artifacts (raw uploads included)."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from farsi_rag.engine import RagEngine


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()
    if not args.yes and input("Delete ALL indexed data? [y/N] ").strip().lower() != "y":
        print("aborted")
        return 1
    RagEngine().clear_database()
    print("database cleared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
