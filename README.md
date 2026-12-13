# DocuMind AI — Evaluation-Driven Document Intelligence & Hybrid RAG Platform

> **Hybrid Search (BM25 + pgvector) · Reciprocal Rank Fusion · Cross-Encoder Reranking · Streaming Citations · 120-Question Benchmark Suite · Prometheus & Grafana Observability**

DocuMind AI is an end-to-end, production-structured Retrieval-Augmented Generation (RAG) platform built to demonstrate how retrieval quality, hallucination mitigation, latency, and operating cost can be **measured, compared, and systematically improved** rather than guessed.

---

## Table of Contents
1. [STAR Summary (Engineering Case Study)](#1-star-summary-engineering-case-study)
2. [Problem Statement & Engineering Objectives](#2-problem-statement--engineering-objectives)
3. [System Architecture & Workflow Diagrams](#3-system-architecture--workflow-diagrams)
4. [Technology Stack](#4-technology-stack)
5. [Core Features](#5-core-features)
6. [Project Walkthrough Video (How to Use DocuMind AI)](#6-project-walkthrough-video-how-to-use-documind-ai)
7. [Benchmark Results & Ablation Studies (Measured)](#7-benchmark-results--ablation-studies-measured)
8. [Failure Analysis & Honest Negative Results](#8-failure-analysis--honest-negative-results)
9. [Step-by-Step Local Setup Guide](#9-step-by-step-local-setup-guide)
10. [Free & AWS Student Deployment Guide](#10-free--aws-student-deployment-guide)
11. [Project Structure & Key File Explanations](#11-project-structure--key-file-explanations)
12. [API Endpoints & Testing](#12-api-endpoints--testing)
13. [Limitations & Future Improvements](#13-limitations--future-improvements)

---

## 1. STAR Summary (Engineering Case Study)

- **Situation:** Standard RAG demos rely on single-stage vector search and unverified LLM responses, making it impossible to know whether an error came from bad chunking, missing exact technical terms, poor ranking, or hallucinated generation—and they routinely fabricate answers to out-of-corpus questions.
- **Task:** Design and build a reproducible, evaluation-driven document intelligence platform supporting multi-format ingestion, multiple retrieval strategies, streaming citation-verified Q&A, automated abstention, observability, and a 120-question ablation benchmark.
- **Action:**
  - Built a FastAPI + SQLAlchemy async backend supporting **PostgreSQL + pgvector (HNSW + GIN `tsvector`)** in production/Docker and **SQLite + NumPy** for zero-Docker local development.
  - Implemented document-aware preprocessing (PDF/DOCX/MD/TXT extraction, scanned-PDF rejection, ligature/line-wrap repair, recursive token chunking, SHA-256 deduplication).
  - Engineered a 4-stage retrieval pipeline: **BM25Okapi** (preserving hyphenated/code identifiers) + **Dense (`BAAI/bge-small-en-v1.5`)** + **Reciprocal Rank Fusion (`k=60`)** + **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)**.
  - Added a **Reliability Layer** (prompt-injection flagging, XML context isolation, evidence-calibrated abstention, inline `[Ck]` validation, deterministic sentence faithfulness) and **SSE streaming**.
  - Built an independent 120-question benchmark across 8 experiments with bootstrap 95% confidence intervals, failure taxonomy classification, Prometheus metrics, Grafana dashboards, Locust load tests, and a 10-view React/TypeScript dashboard.
- **Result:** On the 120-question `golden_120_v1` benchmark, Hybrid + Cross-Encoder Reranking improved **MRR@10 from `0.9226` (BM25) and `0.8521` (Dense) to `0.9503`**, lifted **Faithfulness from `0.6632` to `0.9042`**, and raised **Correct Refusal Rate on unanswerable queries from `35.0%` to `95.0%`** with **100% Citation Validity**—while transparently documenting the CPU latency trade-off (`p95 = 6.17s` at `chunk_size=400`, cut to `3.91s` at `chunk_size=150`).

---

## 2. Problem Statement & Engineering Objectives

Most "chat with PDF" prototypes fail in production for four measurable reasons:
1. **Dense embeddings miss exact identifiers** (error codes like `exit code 137`, config flags like `ef_construction`, or ticket IDs like `INC-2026-0914`).
2. **Naive similarity thresholds fail silently**, either hallucinating answers when evidence is absent or refusing valid conceptual queries.
3. **Chunking and top-K choices are guessed** instead of tested against fixed relevance labels.
4. **No telemetry exists** for per-stage latency (embedding vs retrieval vs reranking vs generation), token burn, or failure modes.

DocuMind AI solves these by treating RAG as a **measurable ML systems pipeline**.

---

## 3. System Architecture & Workflow Diagrams

### End-to-End Platform Architecture

```mermaid
flowchart LR
    UI["React + TypeScript UI\n(10 Views · SSE Stream)"] --> API["FastAPI REST + SSE\n(Auth · Rate Limit · Request ID)"]

    subgraph Ingestion["Ingestion & Indexing"]
        UP["PDF / DOCX / MD / TXT"] --> EXT["Extractors + Scanned PDF Guard"]
        EXT --> CLN["Cleaner + Recursive Token Chunker"]
        CLN --> EMB["BAAI/bge-small-en-v1.5\n(384-dim L2-normalized)"]
        EMB --> DB[("PostgreSQL 16 + pgvector HNSW\n(or SQLite local dev)")]
    end

    subgraph Retrieval["Hybrid Retrieval & Guardrails"]
        API --> BM25["BM25Okapi\n(Keyword + Code Tokens)"]
        API --> DENSE["Dense Cosine Search"]
        BM25 --> RRF["Reciprocal Rank Fusion\nRRF k=60"]
        DENSE --> RRF
        RRF --> RERANK["Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2"]
        RERANK --> GUARD["Abstention & Prompt-Injection\nGuardrails"]
        GUARD --> LLM["Configurable LLM\n(OpenAI-Compatible / Local Grounded)"]
        LLM --> CIT["Citation Validator\n& Faithfulness Scorer"]
    end

    API --> Ingestion
    API --> PROM["Prometheus /metrics -> Grafana"]
    EVAL["120-Question Benchmark Runner"] --> Retrieval
```

### Query & Reliability Decision Workflow

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI /chat/stream
    participant Ret as Hybrid + Reranker
    participant Guard as Reliability Layer
    participant LLM as LLM Provider

    User->>API: POST /api/v1/chat/stream (question, strategy, top_k)
    API->>Ret: Run BM25 + Dense -> RRF -> Cross-Encoder
    Ret-->>API: Ranked chunks + stage timings
    API-->>User: SSE event: retrieval (chunks & scores)
    API->>Guard: assess_evidence(query, chunks)
    alt Insufficient Evidence
        Guard-->>API: abstain = true
        API-->>User: SSE event: token (controlled abstention message)
    else Sufficient Evidence
        Guard-->>API: sanitized XML <context_chunk> prompt
        API->>LLM: Stream grounded completion
        LLM-->>API: Token deltas + usage
        API-->>User: SSE event: token (streamed)
        API->>Guard: verify_citations_and_faithfulness()
    end
    API-->>User: SSE events: citations, metrics (TTFT, tokens, $), done
```

---

## 4. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Backend API** | Python 3.11+, FastAPI, Pydantic v2, Uvicorn | Async REST + SSE streaming, validation, OpenAPI docs |
| **Database & Vectors** | PostgreSQL 16 + `pgvector` (HNSW + `tsvector`), SQLAlchemy 2.0, Alembic | Production persistence & vector search (with SQLite fallback for zero-Docker local runs) |
| **ML & Retrieval** | `sentence-transformers`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `rank-bm25`, NumPy | Embeddings, sparse search, RRF fusion, cross-encoder reranking |
| **Document Parsing** | `PyMuPDF`, `python-docx`, `tiktoken` | PDF/DOCX/MD/TXT extraction, scanned PDF detection, token-aware chunking |
| **LLM Interface** | `openai` async SDK + `LocalGroundedSynthesizer` | OpenAI/Groq/Ollama support plus $0 offline extractive synthesis |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Lucide | 10-page dashboard: upload, viewer, streaming chat, retrieval lab, eval comparisons |
| **Testing & Load** | Pytest, `httpx`, Locust, Ruff | Unit, integration, E2E, regression gate, load testing, linting |
| **Monitoring & Ops** | Prometheus, Grafana, Docker Compose, GitHub Actions | Metrics scraping, dashboards, containerized deployment, CI checks |

---

## 5. Core Features

- **Document Ingestion & Preprocessing:** Multi-format uploads (`.pdf`, `.docx`, `.md`, `.txt`), 25 MB limit, SHA-256 duplicate rejection (`409`), explicit `422 SCANNED_PDF_NO_OCR` error for image-only PDFs (optional OCR toggle), PDF soft-wrap & ligature repair, recursive/fixed token chunking, and incremental re-indexing that skips unchanged chunk embeddings.
- **4-Mode Retrieval Engine:** Switch dynamically between `bm25`, `dense`, `hybrid` (RRF `k=60`), and `hybrid_rerank` (`ms-marco-MiniLM-L-6-v2`) with stage-by-stage ranks and timings returned in every response.
- **Grounded Q&A & Reliability Guardrails:** Streaming SSE answers, inline `[C1]`..`[Ck]` citations validated against retrieved chunks (fabricated tags stripped), prompt-injection pattern detection (`<|im_start|>`, `ignore previous instructions`), XML tag escaping, and calibrated abstention for unanswerable questions.
- **10-View Interactive UI:** Dashboard, Document Library, Upload Documents, Document Viewer, AI Chat, Source & Citation Viewer, Retrieval Experiment Lab (4-way side-by-side query tester), Evaluation Dashboard, Experiment Comparison, and System Performance Dashboard.

---

## 6. Project Walkthrough Video (How to Use DocuMind AI)

This walkthrough demonstrates the end-to-end user workflow: uploading documents, inspecting extracted chunks, running streaming RAG Q&A with verified citations and abstention, comparing retrieval strategies in the Retrieval Lab, and reviewing evaluation benchmarks.

<video src="https://drive.google.com/uc?export=download&id=1hLPhKytuNq8B2x_XoCL-Eg3nP4uey_Y_" controls preload="metadata" playsinline width="100%">
  <p>Your viewer does not support inline HTML5 video playback from Google Drive. <a href="https://drive.google.com/file/d/1hLPhKytuNq8B2x_XoCL-Eg3nP4uey_Y_/view?usp=sharing">Watch the DocuMind AI walkthrough video on Google Drive</a>.</p>
</video>

> **Interactive Player Link (Play / Pause / Speed / Seek / Fullscreen):**
> **[Watch DocuMind AI Usage Walkthrough on Google Drive](https://drive.google.com/file/d/1hLPhKytuNq8B2x_XoCL-Eg3nP4uey_Y_/view?usp=sharing)**
> *(Note: GitHub's README renderer strips external `<video>` embeds unless uploaded as a native GitHub release/PR video asset; clicking the Google Drive link above opens the full player with play, pause, scrubbing, speed, and fullscreen controls.)*

### Walkthrough Sequence
1. **Upload & Index (`Upload Documents`):** Upload PDF, DOCX, Markdown, or TXT files with configurable chunk size, overlap, and strategy.
2. **Inspect Chunks (`Document Library` & `Document Viewer`):** Verify page numbers, section headings, token counts, and SHA-256 hashes.
3. **Ask Grounded Questions (`AI Chat` & `Source & Citations`):** Stream SSE answers with clickable `[C1]`–`[Ck]` citations, faithfulness scores, and automatic abstention on out-of-corpus queries.
4. **Compare Strategies (`Retrieval Lab`):** Run one query simultaneously across `BM25`, `Dense`, `Hybrid RRF`, and `Hybrid + Cross-Encoder`.
5. **Measure Quality (`Evaluation` & `Exp. Comparison`):** Trigger 120-question benchmarks and inspect failure modes and latency/cost trade-offs.

---

## 7. Benchmark Results & Ablation Studies (Measured)

All experiments were executed against **`golden_120_v1`** (`curated_synthetic_corpus_v1`, **120 questions**: 30 factual, 20 conceptual, 20 multi-hop, 15 technical terminology, 15 ambiguous, 20 unanswerable) across 8 multi-format documents (`evaluation/reports/benchmark_summary.json`).

### Experiment 1–4: Retrieval Strategy Comparison (`chunk_size=400`, `top_k=5`)

| Experiment | Strategy | Recall@5 (95% CI) | Hit@5 | MRR@10 | nDCG@10 | Faithfulness | Citation Acc | Refusal Acc | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Exp1_BM25_Baseline` | `bm25` | 0.9150 `[0.868, 0.957]` | 0.970 | 0.9226 | 0.9088 | 0.6632 | 0.6944 | 0.3500 | 5.9 | 12.3 |
| `Exp2_Dense_BGE_Small` | `dense` | 0.9000 `[0.847, 0.947]` | 0.940 | 0.8521 | 0.8664 | 0.7722 | 0.7646 | 0.5500 | 72.3 | 166.7 |
| `Exp3_Hybrid_RRF_k60` | `hybrid` | 0.9250 `[0.880, 0.962]` | 0.980 | 0.9082 | 0.9055 | 0.7417 | 0.7431 | 0.3500 | 75.0 | 131.3 |
| `Exp4_Hybrid_RRF_CrossEncoder` | `hybrid_rerank` | **0.9383** `[0.898, 0.975]` | **0.980** | **0.9503** | **0.9359** | **0.9042** | **0.8333** | **0.9500** | 3267.1 | 6166.9 |

### Experiments 5–8: Ablation Studies (`golden_120_v1`)

| Ablation Group | Experiment | Config Variation | Recall@5 | MRR@10 | nDCG@10 | Faithfulness | Refusal Acc | p95 (ms) | Projected GPT-4o-mini $/1k |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Chunk Size | `Exp5_ChunkSize_150` | `150` tok / `25` overlap (29 chunks) | **0.9433** | **0.9513** | 0.9292 | 0.9069 | 0.9500 | 3914.9 | `$0.0592` |
| Chunk Size | `Exp4` (Baseline Hybrid+CE) | `400` tok / `60` overlap (23 chunks) | 0.9383 | 0.9503 | **0.9359** | 0.9042 | 0.9500 | 6166.9 | `$0.0729` |
| Chunk Size | `Exp5_ChunkSize_800` | `800` tok / `120` overlap (23 chunks) | 0.9383 | 0.9503 | 0.9359 | 0.9042 | 0.9500 | 4568.9 | `$0.0729` |
| Top-K | `Exp6_TopK_3` | `top_k = 3` | 0.9383 | 0.9503 | 0.9359 | **0.9104** | 0.9500 | 132.7* | **`$0.0535`** |
| Top-K | `Exp6_TopK_10` | `top_k = 10` | 0.9383 | 0.9503 | 0.9359 | 0.9042 | 0.9500 | 111.7* | `$0.1234` |
| Embedding Model | `Exp7_EmbedModel_MiniLM_L6_v2` | `all-MiniLM-L6-v2` (dense-only) | 0.9083 | 0.8666 | 0.8726 | 0.7764 | 0.4000 | **56.5** | `$0.0846` |
| Rerank Pool | `Exp8_RerankPool_10` | `rerank_top_n = 10` | **0.9483** | 0.9497 | 0.9310 | 0.9083 | 0.9500 | 131.8* | `$0.0719` |
| Rerank Pool | `Exp8_RerankPool_40` | `rerank_top_n = 40` | 0.9383 | 0.9501 | 0.9339 | 0.9042 | 0.9500 | 1059.4* | `$0.0728` |

*\*Note: `Exp6` and `Exp8` shared cached Cross-Encoder pair scores from `Exp4` on the 2-CPU benchmark host (`avg_rerank_ms` on cold uncached inference scales linearly: ~1.85s for pool=10 vs ~3.70s for pool=20). Actual local runtime API cost with `local_grounded` is `$0.00`; projected hosted column uses OpenAI `gpt-4o-mini` rates (`$0.15/1M` input, `$0.60/1M` output) on measured token counts.*

### Per-Category Hit Rate@5 (`Exp4_Hybrid_RRF_CrossEncoder`)

| Category | Questions | Hit Rate@5 |
|---|---:|---:|
| `factual_lookup` | 30 | **100.0%** |
| `conceptual` | 20 | **100.0%** |
| `multi_hop` | 20 | **100.0%** |
| `technical_terminology` | 15 | **100.0%** |
| `ambiguous` | 15 | **86.7%** |
| `unanswerable` | 20 | **95.0%** *(Correct Refusal Rate)* |

---

## 8. Failure Analysis & Honest Negative Results

Out of 120 questions in `Exp4`, **49** were flagged by our strict quality gate (`evaluation/failure_analysis/failure_report.md`):
- `generation_failure`: **33** — Mostly caused by `token_f1 < 0.22` when concise 6-word expected answers are compared against full extracted sentences under `local_grounded` synthesis, plus 1-2 multi-sentence PDF extracts where sentence boundaries split mid-phrase.
- `abstention_failure`: **11** — `10` false refusals on answerable queries (e.g., `F08` *"What is the maximum allowed file upload size?"* where Cross-Encoder scored conservatively below `0.45` with low unigram overlap) and `1` missed refusal out of 20 unanswerable queries.
- `context_construction_failure`: **3** — Multi-hop queries whose full answer required facts scattered across multiple chunks beyond concise extraction.
- `ranking_failure`: **2** — Broad ambiguous queries (`A02`: *"What is the size limit or cap?"*) where 2 of the 4 scattered size-limit chunks fell outside `top_k=5`.

**Negative / Counter-Intuitive Results Observed:**
1. **Dense-only (`0.9000`) scored below BM25 (`0.9150`)** because exact symbols (`ef_construction`, `INC-2026-0914`, `OOMKilled`) favor lexical matching.
2. **Reranking 20 chunks on a 2-vCPU machine adds ~3.3–3.7s latency**, whereas halving the pool (`rerank_top_n=10`) or shrinking chunks (`150` tokens) cuts compute in half while improving Recall@5 (`0.9483` / `0.9433`).

---

## 9. Step-by-Step Local Setup Guide

### Prerequisites
- Python **3.11+**
- Node.js **20+** & npm
- *(Optional)* Docker Desktop for PostgreSQL + `pgvector`, Prometheus, and Grafana

### Option 1: Run Locally Without Docker (Fastest — SQLite + Real ML Models)

1. **Clone and create a virtual environment:**
   ```bash
   git clone <YOUR_REPO_URL> documind-ai
   cd documind-ai
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   ```

2. **Install backend dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
   *(Default `.env` uses `sqlite+aiosqlite:///./data/documind.db`, real `BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`, and $0 `local_grounded` synthesis. To use Groq/OpenAI/Ollama, set `LLM_PROVIDER=openai_compatible` and `LLM_API_KEY`.)*

4. **Seed the 8-document evaluation corpus:**
   ```bash
   python scripts/seed_corpus.py
   ```

5. **Start the FastAPI backend:**
   ```bash
   uvicorn app.main:app --app-dir backend --reload --port 8000
   ```
   Open Swagger docs at `http://localhost:8000/docs`.

6. **Start the React frontend (in a new terminal):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open the UI at `http://localhost:5173`.

### Option 2: Run Full Production Stack with Docker Compose (PostgreSQL + pgvector + Prometheus + Grafana)

```bash
cp .env.example .env
docker compose up -d --build
docker compose exec backend python scripts/seed_corpus.py
```
- **Web App:** `http://localhost:3000`
- **Swagger API:** `http://localhost:8000/docs`
- **Prometheus:** `http://localhost:9090`
- **Grafana:** `http://localhost:3001` (`admin` / `admin`)

---

## 10. Free & AWS Student Deployment Guide

A dedicated, step-by-step free deployment walkthrough—including **AWS EC2 Free Tier (`t2.micro` / `t3.micro` with 2 GB swap to prevent OOM)**, **AWS Student Credit (`t3.small`)**, and **100% forever-free Hugging Face Spaces (16 GB RAM) + Neon Postgres (`pgvector`) + Vercel/CloudFront**—is provided in:

👉 **[DEPLOYMENT.md](file:///d:/Master%20Project/DocuMind%20AI/DEPLOYMENT.md)**

---

## 11. Project Structure & Key File Explanations

```text
documind-ai/
├── backend/
│   ├── alembic/                 # PostgreSQL + pgvector HNSW & GIN migrations
│   ├── app/
│   │   ├── api/routes/          # FastAPI endpoints (documents, search, chat, eval, health)
│   │   ├── core/                # Pydantic Settings, JSON logging, auth, rate limits, error handlers
│   │   ├── database/            # Async SQLAlchemy engine (Postgres + SQLite dual support)
│   │   ├── embeddings/          # Batched Sentence Transformers encoder + retry fallback
│   │   ├── evaluation/          # Async evaluation runner connected to API
│   │   ├── generation/          # LLM provider abstraction + SSE streaming RAG orchestrator
│   │   ├── ingestion/           # PDF/DOCX/MD/TXT extractors, scanned-PDF guard, dedup
│   │   ├── models/              # ORM tables + EmbeddingVector TypeDecorator
│   │   ├── monitoring/          # Prometheus counters & latency histograms
│   │   ├── preprocessing/       # Ligature/wrap cleaner + token-aware recursive chunker
│   │   ├── reliability/         # Prompt-injection guard, abstention, citation verification
│   │   └── retrieval/           # BM25Okapi, pgvector/NumPy dense search, RRF fusion
│   └── tests/                   # Unit, API E2E, and evaluation regression tests
├── frontend/                    # React + TypeScript + Tailwind 10-view dashboard
├── evaluation/
│   ├── corpus/                  # 8 multi-format documents (PDF, DOCX, MD, TXT)
│   ├── datasets/                # golden_120.json (120 anchor-verified questions)
│   ├── metrics/                 # Retrieval, generation, and reliability metrics + bootstrap CI
│   ├── benchmarks/              # Reproducible 8-experiment ablation runner
│   ├── failure_analysis/        # 8-category failure classifier & reports
│   └── reports/                 # Measured JSON, CSV, and Markdown outputs
├── monitoring/                  # Prometheus config & Grafana dashboard JSON
├── scripts/                     # Corpus seeder & Locust load test
├── docs/                        # Architecture, API, evaluation, experiments, limitations
├── DEPLOYMENT.md                # Free & AWS Student deployment guide
└── docker-compose.yml           # Full containerized production stack
```

### Important File Explanations

- **`backend/app/retrieval/hybrid.py`** — *Responsibility:* Multi-stage retrieval orchestration & Reciprocal Rank Fusion (`reciprocal_rank_fusion`). Combines unbounded BM25 scores and bounded `[-1, 1]` cosine scores using ordinal ranks (`RRF(d) = sum(1 / (60 + rank_i))`), then passes top-N candidates to the cross-encoder while recording every stage's rank and latency.
- **`backend/app/reranking/cross_encoder.py`** — *Responsibility:* Joint `(query, passage)` cross-attention scoring via `cross-encoder/ms-marco-MiniLM-L-6-v2` with sigmoid normalization (`0..1`), exposing a calibrated relevance signal used by both ranking and abstention.
- **`backend/app/reliability/guardrails.py`** — *Responsibility:* Prevents unsupported claims and indirect prompt injections. Flags override patterns (`detect_prompt_injection`), escapes XML tags, runs `assess_evidence()`, strips hallucinated `[Ck]` references, and computes deterministic sentence-level faithfulness.
- **`backend/app/preprocessing/chunker.py`** — *Responsibility:* `DocumentChunker` splits along natural section/paragraph boundaries using `tiktoken` token counts (`400` tokens / `60` overlap default), retains page numbers and section headings, and deduplicates identical content via SHA-256 hashes.
- **`backend/app/models/entities.py`** — *Responsibility:* Defines SQLAlchemy models (`Document`, `DocumentChunk`, `Conversation`, `ChatMessage`, `EvaluationRun`, `QueryLog`) and `EmbeddingVector(TypeDecorator)` so the exact same code uses `pgvector.Vector(384)` on PostgreSQL and `JSON` on SQLite.
- **`evaluation/benchmarks/run_benchmarks.py`** — *Responsibility:* Executes all 8 reproducible experiments with per-experiment checkpointing, content-hash rerank memoization, bootstrap CIs, token/cost projection, and automated failure categorization.

---

## 12. API Endpoints & Testing

Full endpoint specification is documented in [docs/api.md](file:///d:/Master%20Project/DocuMind%20AI/docs/api.md).

### Run Automated Tests & Linter
```bash
# Lint & format verification
ruff check backend evaluation scripts

# Unit, API integration, SSE streaming, and regression gate tests
pytest backend/tests -v

# Frontend TypeScript & production build check
cd frontend && npm run build

# Optional Locust load test (with backend running on :8000)
locust -f scripts/locustfile.py --host http://localhost:8000 --users 10 --spawn-rate 2 --run-time 30s --headless
```

---

## 13. Limitations & Future Improvements

See [docs/limitations.md](file:///d:/Master%20Project/DocuMind%20AI/docs/limitations.md) for full details. Key trade-offs:
- **CPU Cross-Encoder latency:** ~3.3s p50 on 2 vCPUs at `chunk_size=400`; deploying quantized ONNX/INT8 cross-encoder weights or capping `rerank_top_n=10` cuts latency >50%.
- **Offline synthesis vs hosted LLM:** Default `local_grounded` avoids paid API keys and hallucinations at the cost of extractive phrasing; plugging in Groq/OpenAI via `.env` enables full abstractive synthesis and RAGAS LLM-as-judge scoring.
- **Future work:** Query rewriting for multi-hop decomposition, parent-document chunk expansion for `context_construction_failure` cases, and ONNX Runtime acceleration for CPU inference.
