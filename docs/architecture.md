# System Architecture — DocuMind AI

DocuMind AI is organized as a modular, evaluation-driven Retrieval-Augmented Generation (RAG) platform with clear boundaries between ingestion, preprocessing, indexing, hybrid retrieval, cross-encoder reranking, reliability guardrails, and observability.

## End-to-End Request & Data Flow

```mermaid
flowchart TB
    subgraph Ingestion["1. Document Ingestion & Indexing"]
        U["PDF / DOCX / MD / TXT Upload"] --> V["Validation & SHA-256 Dedup"]
        V --> E["Extractors (PyMuPDF / python-docx)"]
        E --> C["Clean + Recursive Token Chunker (400t / 60t)"]
        C --> EMB["BAAI/bge-small-en-v1.5 (384-d L2-norm)"]
        EMB --> DB[("PostgreSQL + pgvector HNSW\n(or SQLite local dev)")]
    end

    subgraph Query["2. Hybrid Retrieval & Grounded Q&A"]
        Q["User Question"] --> BM25["BM25Okapi Sparse Search"]
        Q --> QEMB["BGE Query Prefix + Embedding"]
        QEMB --> DENSE["Dense Cosine Search"]
        BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
        DENSE --> RRF
        RRF --> CE["Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2 (top-N=20)"]
        CE --> GUARD{"Evidence & Injection\nGuardrails"}
        GUARD -- "Insufficient" --> ABS["Controlled Abstention"]
        GUARD -- "Sufficient" --> LLM["LLM Provider\n(OpenAI-Compatible / Local Grounded)"]
        LLM --> CIT["Citation Validator & Faithfulness"]
        CIT --> SSE["FastAPI SSE Stream -> React UI"]
    end
```

## Key Architectural Decisions

### 1. Dual-Dialect Storage (`PostgreSQL + pgvector` & `SQLite` Local Mode)
Production deployments run PostgreSQL 16 with `pgvector` (HNSW `vector_cosine_ops` index) and GIN `to_tsvector('english', content)` full-text indexes, managed via Alembic (`backend/alembic/versions/001_initial_schema.py`). To keep local development and CI reproducible without requiring Docker on every developer laptop, `EmbeddingVector` uses a SQLAlchemy `TypeDecorator` that transparently maps to `pgvector.Vector(384)` on Postgres and `JSON` + vectorized NumPy cosine similarity on SQLite.

### 2. Why `BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`?
- **Bi-encoder (`bge-small-en-v1.5`, 384-dim):** Small enough (~135 MB FP32) for 2-vCPU deployment without a GPU, while achieving strong semantic retrieval quality.
- **Cross-encoder (`ms-marco-MiniLM-L-6-v2`):** Evaluates `(query, chunk)` pairs jointly with cross-attention, recovering exact phrasing nuances missed by bi-encoders. Capping the candidate pool (`rerank_top_n = 20`) bounds CPU latency.

### 3. Why Reciprocal Rank Fusion (`k = 60`)?
BM25 produces unbounded positive scores while cosine similarity lies in `[-1, 1]`. Linear score blending breaks whenever corpus lengths or query term frequencies shift. RRF fuses rankings purely by ordinal rank (`1 / (60 + rank)`), eliminating per-corpus calibration.

### 4. Separation of Reliability & Generation
Document chunks are treated as **untrusted input**: they are scanned for prompt-injection phrases (`detect_prompt_injection`), XML-escaped, and wrapped in `<context_chunk>` tags. Before generation, `assess_evidence()` checks retrieval confidence and term coverage; after generation, `verify_citations_and_faithfulness()` strips any out-of-range `[Ck]` citations and computes deterministic sentence-level support.
