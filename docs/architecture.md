# Architecture

## Layers

| Layer | Location | Responsibility |
|-------|----------|----------------|
| UI | `app/` | Streamlit pages and components. No business logic. |
| Service layer | `src/farsi_rag/client.py` | `ApiClient` (HTTP) and `LocalClient` (in-process) with an identical interface; `create_client()` picks the API when `/api/health` responds, otherwise local mode. |
| API | `api/` | Thin FastAPI routes over `RagEngine`; Pydantic request/response schemas. |
| Facade | `src/farsi_rag/engine.py` | `RagEngine` wires ingestion, indexing, retrieval and generation. Dependencies (embedders, store, LLM) are injectable for tests. |
| Core | `src/farsi_rag/*` | Ingestion, embeddings, indexing, retrieval, generation, evaluation, observability. |
| Data | `data/` | All generated artifacts: raw uploads, interim extractions, processed chunks, vector DB, evaluation results. |

## Component diagram

```mermaid
flowchart TB
    subgraph Presentation
      ST[Streamlit pages]
      CL[ApiClient / LocalClient]
    end
    subgraph Backend
      FA[FastAPI routes]
      EN[RagEngine]
      Q[JobQueue - background ingestion]
    end
    ST --> CL
    CL -->|HTTP| FA
    CL -. in-process .-> EN
    FA --> EN
    EN --> Q

    subgraph Core
      ING[IngestionPipeline]
      IDX[Indexer]
      RET[Retriever]
      GEN[AnswerGenerator]
    end
    EN --> ING --> IDX
    EN --> RET --> GEN
    IDX --> VS[(VectorStore: Chroma | Qdrant)]
    RET --> VS
    GEN --> GQ[GroqClient]
```

## Ingestion sequence

```mermaid
sequenceDiagram
    participant U as User
    participant E as RagEngine
    participant P as IngestionPipeline
    participant I as Indexer
    participant V as VectorStore
    U->>E: upload(file)
    E->>P: save_raw + process
    P->>P: PDF: text layer, tables, images; scanned page -> OCR
    P->>P: normalize, chunk per page, caption images
    P-->>E: chunks + image records
    E->>I: index (embed text, embed images)
    I->>V: upsert vectors + metadata
    E->>E: persist chunks to data/processed, update registry
```

## Query sequence

```mermaid
sequenceDiagram
    participant U as User
    participant G as AnswerGenerator
    participant R as Retriever
    participant L as Groq
    U->>G: Persian question
    G->>R: retrieve(question)
    R-->>G: top_k chunks + images
    alt insufficient evidence
      G-->>U: refusal sentence (no LLM call)
    else
      G->>L: system prompt + numbered context
      L-->>G: answer with [file, page X]
      G->>G: validate citations against retrieved chunks
      G-->>U: answer + citations + images (or refusal)
    end
```

## Key design decisions

- **Pluggable stores.** `VectorStore` (`indexing/base.py`) is implemented by `ChromaStore` (default, embedded) and `QdrantStore`; choose with `VECTOR_DB`. Contract tests run against both.
- **Embedder fallback.** `embeddings/factory.py` tries `EMBEDDING_MODEL` and falls back to `FALLBACK_EMBEDDING_MODEL`; `EMBEDDING_BACKEND=hash` gives an offline deterministic embedder for tests.
- **Chunks are persisted** under `data/processed/chunks`, so *Rebuild index* re-embeds without re-running OCR.
- **Page-bounded chunks** keep citations accurate: a chunk never spans two pages.
- **Stable ids.** `file.pdf::page_N::text_K`, `::table_K`, `::figure_K` — used by evaluation.
- **Local mode.** The UI works without the API; both modes return the same JSON-shaped dictionaries.
- **Secrets.** `GROQ_API_KEY` is a `SecretStr`, never logged, never returned by the API.

## Deviations from the original folder spec

Two small additions were needed for the requirements to hold together: `src/farsi_rag/engine.py` (the facade) and `src/farsi_rag/client.py` (the service layer), plus `embeddings/base.py` and `indexing/base.py` for the interfaces. Everything else follows the specified tree.
