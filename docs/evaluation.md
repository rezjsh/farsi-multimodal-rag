# Evaluation

## Dataset

`data/eval/golden_dataset_fa.jsonl` — 40 Persian questions over the demo corpus `data/eval/demo_corpus/report.pdf`.

| Type | Count |
|------|-------|
| text | 12 |
| table | 7 |
| image | 5 |
| multi_hop | 5 |
| unanswerable | 5 |
| spelling_variant | 3 |
| zwnj | 3 |

Format (one JSON object per line):

```json
{"id": "q_001", "question": "...", "ground_truth": "...",
 "relevant_chunk_ids": ["report.pdf::page_1::text_1"], "relevant_image_ids": [],
 "expected_citations": ["report.pdf، صفحه ۱"], "should_answer": true, "question_type": "text"}
```

Chunk and image ids are **computed** by `scripts/create_golden_dataset.py`, which ingests the demo PDF with the real pipeline and locates each question's evidence string, so ids match the current chunker. Re-run it after changing chunking settings. To evaluate your own corpus, ingest your documents and write a JSONL in the same format (`--dataset path`).

## Metrics

| Metric | Definition |
|--------|------------|
| Recall@1/3/5 | Fraction of relevant ids (chunks + images) in the top-k |
| Precision@5 | Relevant hits in top-5 / 5 |
| MRR@5 | Reciprocal rank of the first relevant hit |
| nDCG@5 | Binary-relevance nDCG |
| Faithfulness | Share of answer sentences supported by the retrieved context (content-token overlap, numbers must appear in the context) |
| Answer relevancy | Cosine similarity of question and answer embeddings (token-F1 fallback) |
| Citation accuracy | Overlap of cited `(file, page)` pairs with `expected_citations`, penalizing invalid tags |
| Refusal accuracy | On `should_answer=false`: refused? (also reports false refusals on answerable questions) |
| Latency / tokens | End-to-end ms and Groq total tokens per query |

Retrieval metrics skip unanswerable questions. Faithfulness and relevancy are cheap lexical/embedding proxies, not LLM judges; use RAGAS for a second opinion.

## Running

```bash
uv run python scripts/run_evaluation.py                    # retrieval + generation (needs GROQ_API_KEY)
uv run python scripts/run_evaluation.py --skip-generation  # retrieval only, no API calls
uv run python scripts/run_evaluation.py --limit 10
```

Outputs go to `data/eval/results/` (CSV with BOM for Excel, plus JSON). The **ارزیابی** page runs the same code, shows summary tables, a per-type breakdown and failed examples (question, generated answer, reference, retrieved context), and exports CSV.

The corpus must be indexed first (`make ingest FILES=data/eval/demo_corpus/report.pdf`).

## RAGAS (optional)

`uv sync --extra ragas` installs RAGAS. `evaluation/ragas_eval.py` wraps it and degrades gracefully when it or an LLM/embedding wrapper is unavailable; the local metrics above always run. RAGAS APIs change between versions, so treat that wrapper as best-effort.
