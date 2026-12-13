# API Reference — DocuMind AI

Interactive OpenAPI/Swagger documentation is available at `/docs` (and ReDoc at `/redoc`) when the FastAPI server is running. All business routes are exposed at `/api/v1/...` (and aliased at root for compatibility).

## Authentication & Rate Limiting
- **Optional API Key:** Set `API_KEY` in `.env`. When set, pass `X-API-Key: <key>` on protected endpoints.
- **Rate Limits:** Powered by `slowapi` (30 req/min on `/documents/upload`, `/chat`, `/chat/stream`; 60 req/min on `/search`).
- **Request Tracing:** Every response includes `X-Request-ID`, correlated in structured JSON logs.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check (`status`, `version`, `environment`). |
| `GET` | `/ready` | Readiness check (DB connectivity + model load state). |
| `GET` | `/metrics` | Prometheus exposition endpoint. |
| `GET` | `/api/v1/system/stats` | Aggregated query latency (p50/p95), token counts, and estimated cost. |
| `POST` | `/api/v1/documents/upload` | Multipart upload (`.pdf`, `.docx`, `.txt`, `.md`) with chunking config & SHA-256 dedup. |
| `GET` | `/api/v1/documents` | List documents (optional `?status=ready\|failed`). |
| `GET` | `/api/v1/documents/{document_id}` | Inspect document metadata and all extracted chunks. |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document, chunks, and source file. |
| `POST` | `/api/v1/documents/{document_id}/reindex` | Re-chunk and re-embed (reusing unchanged chunk embeddings). |
| `POST` | `/api/v1/search` | Search using `bm25`, `dense`, `hybrid`, or `hybrid_rerank` with stage scores & timings. |
| `POST` | `/api/v1/chat` | Non-streaming grounded Q&A with citations, abstention, and cost metadata. |
| `POST` | `/api/v1/chat/stream` | Server-Sent Events (`retrieval`, `token`, `citations`, `metrics`, `done`). |
| `GET` | `/api/v1/conversations` | List saved conversations. |
| `GET` | `/api/v1/conversations/{id}` | Retrieve full conversation history with citations. |
| `POST` | `/api/v1/evaluation/run` | Trigger benchmark evaluation (`dev`, `test`, or `all` split) as a background task. |
| `GET` | `/api/v1/evaluation/runs` | List stored evaluation runs. |
| `GET` | `/api/v1/evaluation/runs/{run_id}` | Inspect metrics, latency, cost, and failure analysis for a run. |
| `GET` | `/api/v1/evaluation/compare` | Compare completed runs against the BM25 baseline. |
| `GET` | `/api/v1/evaluation/published-reports` | Serve offline CLI benchmark results from `evaluation/reports/benchmark_summary.json`. |
