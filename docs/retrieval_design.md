# Retrieval design

## Chunk types

| `kind` | Source | Notes |
|--------|--------|-------|
| `text` | PDF text layer | Sentence-aware chunks, `CHUNK_SIZE` chars with `CHUNK_OVERLAP` carry-over, never crossing pages |
| `ocr` | Scanned pages / image files | Same chunking after OCR |
| `table` | `page.find_tables()` | Markdown rendering, one chunk per table |
| `image` | Caption/OCR of an extracted figure | Links to the image record via `image_id` |

Images also get CLIP vectors in a separate collection.

## Query path

1. **Query processing** — the question is normalized (display + index forms) and tokenized. Follow-up questions are made standalone with `query_rewrite_fa.txt` when chat history exists and a Groq key is configured (`ENABLE_QUERY_REWRITE`).
2. **Hybrid retrieval** — dense candidates from the vector store (pool = `max(3·top_k, 10)`) are fused with BM25 over the index-normalized text:
   `score = α · dense + (1 − α) · bm25 / max(bm25)`, with `α = HYBRID_ALPHA` (default 0.7).
3. **Reranking** — `score' = 0.65 · score + 0.35 · query-term coverage`. A cross-encoder can replace this later without changing the interface.
4. **Cut-off** — the top `TOP_K` chunks are returned; the first `RERANK_TOP_K` are placed in the LLM context. All `TOP_K` are shown in the UI and used for retrieval metrics.
5. **Images** — images attached to the top chunks (captions/OCR) plus CLIP text→image hits (`IMAGE_TOP_K`).
6. **Sufficiency check** — if the best fused score is below `MIN_RELEVANCE` (or there is no lexical support for a weak score), the system answers with the refusal sentence without calling Groq.

## Generation guardrails

- The system prompt (`generation/prompts/answer_fa.txt`) allows only context-based Persian answers, requires `[file_name, page X]` after every claim, requires naming table/figure sources, and prescribes the exact refusal sentence.
- `citation.py` parses tags (Latin or Persian digits, `page`/`صفحه`) and keeps only those that match a retrieved chunk.
- If the answer has no valid citation, the model gets one correction retry; if it still has none, the answer becomes the refusal. Invalid tags are stripped.

## Tuning

- Calibrate `MIN_RELEVANCE` and `HYBRID_ALPHA` with the evaluation page: raise the threshold if refusal accuracy is low, lower it if answerable questions get refused.
- Dense cosine scores depend on the embedding model; re-tune after switching models and use **Rebuild index**.
- CLIP is English-centric. Persian figure questions mostly succeed through captions/OCR text; improving captions is the biggest lever for image questions.
