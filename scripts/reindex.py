"""Re-embed every stored chunk (use after changing EMBEDDING_MODEL / VECTOR_DB)."""

from __future__ import annotations

import _bootstrap  # noqa: F401

from farsi_rag.engine import RagEngine


def main() -> None:
    engine = RagEngine()
    n = engine.rebuild_index(progress=lambda s, v: print(f"\r{s} {v:4.0%}", end="", flush=True))
    print(f"\nre-indexed {n} chunks into {engine.store.name} with {engine.text_embedder.name}")


if __name__ == "__main__":
    main()
