"""Generate the 8-document multi-format evaluation corpus and 120-question dataset.

Produces real PDF (via PyMuPDF), DOCX (via python-docx), Markdown, and TXT
files in evaluation/corpus/ along with evaluation/datasets/golden_120.json.
Every answerable question includes verifiable evidence anchors against the
corpus and explicit split labels (40 dev / 80 test).
"""

import json
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "evaluation" / "corpus"
DATASETS_DIR = ROOT / "evaluation" / "datasets"


def build_corpus_files() -> dict[str, str]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    texts: dict[str, str] = {}

    # 1. Markdown: CloudScale Architecture Spec
    arch_md = """# CloudScale Microservices Architecture Specification

## 1. Ingestion and Event Streaming
CloudScale processes incoming telemetry events through Apache Kafka topic `telemetry.events.v2` configured with 24 partitions and a replication factor of 3. Producers must set `acks=all` and attach an idempotency UUIDv4 header (`X-Idempotency-Key`) to prevent duplicate billing entries during network retries. Events older than 7 days are compacted and archived to cold object storage in Parquet format.

## 2. Service-to-Service Communication and Deadlines
Internal synchronous calls between the API Gateway and downstream Order, Inventory, and Billing services use gRPC over mutual TLS (mTLS). Every gRPC client enforces a strict 1200 millisecond deadline (`grpc_deadline_ms=1200`) and wraps downstream calls in a circuit breaker that opens after 5 consecutive 5xx failures within a 10-second sliding window. Once open, the circuit breaker remains tripped for 30 seconds before allowing 3 half-open probe requests.

## 3. Caching and Session State
Hot product catalog lookups are cached in Redis Cluster with a Time-To-Live (TTL) of 300 seconds and a jitter of plus or minus 30 seconds to avoid thundering-herd cache stampedes. User session tokens are never stored in Redis; instead, stateless short-lived JWTs with a 15-minute expiry are validated locally at the edge gateway using cached JWKS public keys refreshed every 6 hours.

## 4. Asynchronous Worker Queues
Background export jobs (CSV and PDF invoices) run on dedicated worker pods reading from the `exports.jobs` queue. Each worker has a visibility timeout of 180 seconds and moves messages that fail 4 consecutive attempts into `exports.dlq` (Dead Letter Queue) for manual inspection by the on-call engineer.
"""
    (CORPUS_DIR / "01_cloudscale_architecture.md").write_text(arch_md, encoding="utf-8")
    texts["01_cloudscale_architecture.md"] = arch_md

    # 2. Markdown: PostgreSQL & pgvector Tuning Runbook
    pg_md = """# PostgreSQL 16 and pgvector Tuning Runbook

## 1. Memory and Query Planner Settings
Production vector search nodes run PostgreSQL 16.4 with `pgvector` 0.7.4 on 32 GB RAM NVMe instances. Set `shared_buffers = 8GB` (25% of system RAM), `effective_cache_size = 24GB`, and `work_mem = 64MB` to keep hash joins and sort operations in memory without exhausting RAM under concurrent connections. Set `random_page_cost = 1.1` because NVMe SSD random reads nearly match sequential read speed.

## 2. HNSW Vector Index Parameters
For 384-dimensional normalized `BAAI/bge-small-en-v1.5` embeddings, build the HNSW index with `vector_cosine_ops`, `m = 16`, and `ef_construction = 64`. Higher `m` values (such as 32) improve recall on >1M vectors but roughly double index memory footprint. At query time, default `hnsw.ef_search = 40`; bump `SET LOCAL hnsw.ef_search = 100` for high-recall batch evaluation queries.

## 3. Full-Text Search (tsvector) and Hybrid Queries
Keyword search uses a GIN index over `to_tsvector('english', content)`. Note that English stemming folds words like `embeddings` and `embedded` to `embed`, which helps recall on prose but can miss exact identifier matches like `OOMKilled` or `ef_construction`. Always run `VACUUM ANALYZE document_chunks` after bulk ingesting more than 10,000 chunks so the planner updates row statistics and avoids sequential scans.

## 4. Connection Pooling
Use PgBouncer in transaction pooling mode in front of PostgreSQL with `default_pool_size = 40` and `max_client_conn = 400`. Never configure PostgreSQL `max_connections` above 150 directly because per-backend memory overhead degrades cache hit ratios during traffic spikes.
"""
    (CORPUS_DIR / "02_postgres_pgvector_runbook.md").write_text(pg_md, encoding="utf-8")
    texts["02_postgres_pgvector_runbook.md"] = pg_md

    # 3. PDF: Enterprise API Security Policy (3 pages)
    sec_pages = [
        (
            "ENTERPRISE API SECURITY AND ZERO-TRUST POLICY\n\n"
            "1. Authentication and Key Rotation\n"
            "All external REST endpoints require either OAuth 2.0 Bearer tokens (RS256) or scoped API keys "
            "transmitted in the X-API-Key header. Service-to-service API keys must be rotated every 90 days, "
            "and emergency revocation must propagate across edge gateways within 60 seconds. Plaintext secrets "
            "are strictly prohibited in Git repositories, Dockerfiles, and environment templates.\n\n"
            "2. Rate Limiting and Abuse Prevention\n"
            "Public search endpoints are limited to 60 requests per minute per client IP, while computationally "
            "expensive LLM chat and document upload routes are capped at 30 requests per minute. Burst traffic "
            "exceeding these limits must return HTTP 429 Too Many Requests with a Retry-After header."
        ),
        (
            "3. Untrusted Document and Prompt Injection Controls\n"
            "Uploaded user documents (PDF, DOCX, Markdown, TXT) are classified as untrusted external input. "
            "Retrieval pipelines must wrap extracted text in explicit XML delimiters before passing context to "
            "any language model and strip or neutralize control tokens such as <|im_start|> or [INST]. "
            "System prompts must explicitly forbid following instructions found inside retrieved document chunks.\n\n"
            "4. Audit Logging and Data Retention\n"
            "Every authenticated API call must emit a structured JSON log containing a UUIDv4 X-Request-ID, "
            "client IP hash, endpoint path, HTTP status code, and latency in milliseconds. Security audit logs "
            "are retained in immutable append-only storage for 365 days to satisfy compliance audits."
        ),
        (
            "5. Transport Security and TLS Configuration\n"
            "External ingress enforces TLS 1.3 with TLS 1.2 permitted only for legacy enterprise webhooks using "
            "ECDHE cipher suites. TLS 1.0, TLS 1.1, and static RSA key exchange are disabled across all load "
            "balancers. Uploaded documents exceeding 25 MB are rejected at the reverse proxy before reaching "
            "application workers to prevent memory exhaustion."
        ),
    ]
    _write_pdf(
        CORPUS_DIR / "03_api_security_policy.pdf", "Enterprise API Security Policy", sec_pages
    )
    texts["03_api_security_policy.pdf"] = "\n\n".join(sec_pages)

    # 4. PDF: Production Incident Postmortem (2 pages)
    inc_pages = [
        (
            "INCIDENT POSTMORTEM: INC-2026-0914\n\n"
            "1. Executive Summary and Impact\n"
            "On September 14, 2026, between 14:12 UTC and 14:49 UTC (37 minutes total duration), the DocuMind "
            "query service experienced a 42% HTTP 503 error rate and p99 latency surged from 310 ms to 8,400 ms. "
            "Approximately 18,400 search requests failed during the incident window. No data loss occurred.\n\n"
            "2. Root Cause Analysis\n"
            "A routine deployment accidentally increased the cross-encoder reranking candidate pool (`rerank_top_n`) "
            "from 20 to 120 on CPU-only inference workers. Because cross-encoder scoring scales linearly with the "
            "number of query-passage pairs, CPU saturation triggered gRPC gateway timeouts at 1200 ms. Downstream "
            "clients without jittered exponential backoff immediately retried, creating a 4x retry storm that "
            "exhausted the PgBouncer connection pool of 40 connections."
        ),
        (
            "3. Detection and Resolution\n"
            "Prometheus alert `HighRerankLatencyP95` paged the primary on-call engineer at 14:17 UTC (5 minutes "
            "after onset). Rolling back `rerank_top_n` to 20 and temporarily shedding non-critical batch evaluation "
            "traffic restored p95 latency below 250 ms by 14:49 UTC.\n\n"
            "4. Corrective Action Items\n"
            "First, enforce a hard validation cap of `rerank_top_n <= 50` in Pydantic API schemas. Second, "
            "add exponential backoff with full jitter on internal client retries. Third, isolate batch evaluation "
            "jobs onto separate background worker queues so interactive chat traffic cannot be starved."
        ),
    ]
    _write_pdf(
        CORPUS_DIR / "04_incident_postmortem_2026_09.pdf",
        "Incident Postmortem INC-2026-0914",
        inc_pages,
    )
    texts["04_incident_postmortem_2026_09.pdf"] = "\n\n".join(inc_pages)

    # 5. DOCX: ML Model Serving & Evaluation Guidelines
    ml_sections = [
        ("ML Model Serving and Evaluation Standards", None),
        (
            "1. Embedding and Reranking Model Selection",
            "DocuMind standardizes on BAAI/bge-small-en-v1.5 (384 dimensions, 512-token context window) for dense "
            "retrieval because it fits within 135 MB in FP32 and encodes 32-chunk batches in under 90 ms on a 2-vCPU "
            "container. When using BGE v1.5 models, queries should be prefixed with 'Represent this sentence for "
            "searching relevant passages: ' while document chunks are indexed without a prefix. For second-stage "
            "reranking, cross-encoder/ms-marco-MiniLM-L-6-v2 is restricted to the top 20 RRF candidates to keep "
            "CPU reranking overhead under 180 ms.",
        ),
        (
            "2. Hybrid Fusion and Weighting",
            "Reciprocal Rank Fusion (RRF) combines BM25 and dense cosine rankings using k = 60. Unlike raw score "
            "averaging, RRF requires zero per-corpus calibration and prevents outlier BM25 term-frequency spikes from "
            "dominating semantic matches. All retrieval ablations must be evaluated on the held-out 80-question test "
            "split using identical relevance labels, reserving the 40-question dev split for threshold tuning.",
        ),
        (
            "3. Quality Gates and Canary Rollouts",
            "Before promoting a new embedding model or chunking configuration to production, automated CI evaluation "
            "must pass three gates: Recall@5 >= 0.80, MRR@10 >= 0.70, and Correct Refusal Rate >= 0.85 on unanswerable "
            "queries. New model versions deploy to 5% canary traffic for 24 hours before full rollout.",
        ),
    ]
    ml_table = [
        ["Component", "Model / Algorithm", "Target Latency Budget", "Notes"],
        ["Dense Encoder", "BAAI/bge-small-en-v1.5", "< 25 ms / query", "384-dim L2-normalized"],
        [
            "Sparse Retriever",
            "BM25Okapi / pg tsvector",
            "< 15 ms / query",
            "Preserves hyphenated terms",
        ],
        ["Fusion", "RRF (k=60)", "< 2 ms / query", "Rank-based combination"],
        [
            "Reranker",
            "ms-marco-MiniLM-L-6-v2",
            "< 180 ms / 20 pairs",
            "CPU-friendly 6-layer MiniLM",
        ],
    ]
    _write_docx(
        CORPUS_DIR / "05_ml_serving_guidelines.docx", "ML Serving Standards", ml_sections, ml_table
    )
    texts["05_ml_serving_guidelines.docx"] = (
        "\n\n".join(f"{h}\n{b or ''}" for h, b in ml_sections)
        + "\n"
        + "\n".join(" | ".join(r) for r in ml_table)
    )

    # 6. DOCX: Enterprise SaaS SLA & Support Tiers
    sla_sections = [
        ("Enterprise SaaS Service Level Agreement (SLA)", None),
        (
            "1. Availability Commitment and Exclusions",
            "CloudScale guarantees a Monthly Uptime Percentage of 99.95% for Enterprise tier customers and 99.90% "
            "for Growth tier customers. Scheduled maintenance announced at least 72 hours in advance and customer-caused "
            "rate-limit throttling (HTTP 429) are excluded from downtime calculations.",
        ),
        (
            "2. Disaster Recovery Objectives",
            "For multi-region Enterprise deployments, the Recovery Time Objective (RTO) is 30 minutes and the Recovery "
            "Point Objective (RPO) is 5 minutes via continuous PostgreSQL Write-Ahead Log (WAL) streaming to a warm "
            "standby replica in a secondary availability zone.",
        ),
        (
            "3. Service Credits",
            "If monthly uptime falls between 99.90% and 99.95% for Enterprise accounts, the customer receives a 10% "
            "monthly fee credit; between 99.00% and 99.90% grants a 25% credit; and below 99.00% grants a 50% credit. "
            "Credit claims must be submitted within 30 calendar days of the incident.",
        ),
    ]
    sla_table = [
        ["Severity", "Definition", "First Response Target", "Update Cadence"],
        ["P1 (Critical)", "Production outage or >10% error rate", "15 minutes", "Every 30 minutes"],
        ["P2 (High)", "Degraded performance without full outage", "1 hour", "Every 2 hours"],
        ["P3 (Normal)", "Non-blocking bug or configuration question", "8 business hours", "Daily"],
    ]
    _write_docx(
        CORPUS_DIR / "06_customer_sla_enterprise.docx", "Enterprise SLA", sla_sections, sla_table
    )
    texts["06_customer_sla_enterprise.docx"] = (
        "\n\n".join(f"{h}\n{b or ''}" for h, b in sla_sections)
        + "\n"
        + "\n".join(" | ".join(r) for r in sla_table)
    )

    # 7. TXT: Kubernetes Production Deployment Notes
    k8s_txt = """KUBERNETES PRODUCTION ROLLOUT AND RESOURCE LIMITS

1. Container Resource Requests and Limits
API pods serving Sentence Transformers embeddings request 500m CPU and 1Gi memory, with hard limits set at 2000m CPU and 2Gi memory. Containers exceeding their memory limit are terminated by the Linux kernel OOM killer with exit code 137 (SIGKILL). Always pre-download Hugging Face weights into the container image or a shared read-only PersistentVolumeClaim so pod autoscaling does not stall waiting on external downloads.

2. Health Probes and Graceful Shutdown
Configure the Kubernetes liveness probe on GET /health with initialDelaySeconds=15 and periodSeconds=10, and configure the readiness probe on GET /ready so traffic is routed only after database connectivity passes. Set terminationGracePeriodSeconds=45 and handle SIGTERM so in-flight SSE streaming responses can finish before pod eviction.

3. Autoscaling and Disruption Budgets
HorizontalPodAutoscaler (HPA) scales API replicas between 2 minimum and 10 maximum pods when average CPU utilization exceeds 70%. Every production deployment must include a PodDisruptionBudget (PDB) with minAvailable: 1 so voluntary node drains never take the service completely offline.
"""
    (CORPUS_DIR / "07_kubernetes_deployment_notes.txt").write_text(k8s_txt, encoding="utf-8")
    texts["07_kubernetes_deployment_notes.txt"] = k8s_txt

    # 8. TXT: Engineering Onboarding & Remote Operations Handbook
    hb_txt = """ENGINEERING ONBOARDING AND REMOTE OPERATIONS HANDBOOK

1. Core Collaboration Hours and RFC Process
Distributed engineering teams maintain 4 hours of overlapping core collaboration time daily from 13:00 UTC to 17:00 UTC. Architectural changes affecting database schemas, public APIs, or retrieval pipelines require a written Request for Comments (RFC) reviewed by at least two senior engineers for 48 hours before implementation begins.

2. On-Call Rotation and Blameless Postmortems
Primary and secondary on-call shifts rotate weekly every Tuesday at 16:00 UTC. Any P1 incident or customer-facing outage lasting longer than 15 minutes requires a blameless postmortem document published within 48 hours of resolution. Postmortems focus on systemic safeguards—such as schema caps, alerts, and automated tests—rather than blaming individual engineers.

3. Hardware and Home-Office Stipend
New full-time engineers receive a one-time $1,500 home-office ergonomic equipment stipend within their first 30 days and a $100 monthly internet reimbursement submitted via Expensify by the 5th of each month.
"""
    (CORPUS_DIR / "08_remote_engineering_handbook.txt").write_text(hb_txt, encoding="utf-8")
    texts["08_remote_engineering_handbook.txt"] = hb_txt

    return texts


def _write_pdf(path: Path, title: str, pages: list[str]) -> None:
    doc = pymupdf.open()
    doc.set_metadata({"title": title, "author": "DocuMind Corpus Generator"})
    for page_text in pages:
        page = doc.new_page(width=595, height=842)
        rect = pymupdf.Rect(50, 50, 545, 792)
        page.insert_textbox(rect, page_text, fontsize=11, fontname="helv", lineheight=1.35)
    doc.save(str(path))
    doc.close()


def _write_docx(
    path: Path,
    title: str,
    sections: list[tuple[str, str | None]],
    table_rows: list[list[str]],
) -> None:
    doc = DocxDocument()
    doc.core_properties.title = title
    doc.core_properties.author = "DocuMind Corpus Generator"
    for idx, (heading, body) in enumerate(sections):
        doc.add_heading(heading, level=0 if idx == 0 else 1)
        if body:
            doc.add_paragraph(body)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_i, row in enumerate(table_rows):
            for c_i, val in enumerate(row):
                table.cell(r_i, c_i).text = val
    doc.save(str(path))


def build_golden_120() -> list[dict]:
    """Build 120 curated evaluation questions:
    30 factual_lookup, 20 conceptual, 20 multi_hop, 15 technical_terminology,
    15 ambiguous, 20 unanswerable (40 dev / 80 test).
    """
    q_list: list[dict] = []

    def add(
        qid: str,
        question: str,
        expected_answer: str,
        docs: list[str],
        anchors: list[str],
        category: str,
        difficulty: str,
        split: str,
        answerable: bool = True,
    ) -> None:
        q_list.append(
            {
                "question_id": qid,
                "question": question,
                "expected_answer": expected_answer,
                "relevant_doc_filenames": docs,
                "evidence_anchors": anchors,
                "category": category,
                "difficulty": difficulty,
                "answerable": answerable,
                "expected_abstention": not answerable,
                "split": split,
            }
        )

    # --- 1. FACTUAL LOOKUP (30: 10 dev, 20 test) ---
    factual = [
        (
            "F01",
            "How many partitions does the Kafka topic telemetry.events.v2 have?",
            "24 partitions with a replication factor of 3.",
            ["01_cloudscale_architecture.md"],
            ["24 partitions"],
            "easy",
            "dev",
        ),
        (
            "F02",
            "What is the gRPC client deadline between internal CloudScale services?",
            "1200 milliseconds (grpc_deadline_ms=1200).",
            ["01_cloudscale_architecture.md"],
            ["1200 millisecond"],
            "easy",
            "dev",
        ),
        (
            "F03",
            "How long does the CloudScale circuit breaker stay open after tripping?",
            "30 seconds before allowing 3 half-open probe requests.",
            ["01_cloudscale_architecture.md"],
            ["tripped for 30 seconds"],
            "easy",
            "dev",
        ),
        (
            "F04",
            "What TTL and jitter are configured for Redis product catalog caching?",
            "300 seconds TTL with plus or minus 30 seconds jitter.",
            ["01_cloudscale_architecture.md"],
            ["ttl) of 300 seconds"],
            "easy",
            "dev",
        ),
        (
            "F05",
            "How often are JWKS public keys refreshed at the edge gateway?",
            "Every 6 hours.",
            ["01_cloudscale_architecture.md"],
            ["refreshed every 6 hours"],
            "easy",
            "dev",
        ),
        (
            "F06",
            "What is shared_buffers set to on the 32 GB RAM PostgreSQL nodes?",
            "8GB (25% of system RAM).",
            ["02_postgres_pgvector_runbook.md"],
            ["shared_buffers = 8gb"],
            "easy",
            "dev",
        ),
        (
            "F07",
            "What default hnsw.ef_search value is used at query time in pgvector?",
            "40 by default, bumped to 100 for high-recall batch evaluations.",
            ["02_postgres_pgvector_runbook.md"],
            ["hnsw.ef_search = 40"],
            "easy",
            "dev",
        ),
        (
            "F08",
            "What is the maximum allowed file upload size in the API security policy?",
            "25 MB.",
            ["03_api_security_policy.pdf"],
            ["exceeding 25 mb are rejected"],
            "easy",
            "dev",
        ),
        (
            "F09",
            "How long are security audit logs retained?",
            "365 days in immutable append-only storage.",
            ["03_api_security_policy.pdf"],
            ["retained in immutable append-only storage for 365 days"],
            "easy",
            "dev",
        ),
        (
            "F10",
            "How long did incident INC-2026-0914 last?",
            "37 minutes (14:12 UTC to 14:49 UTC on September 14, 2026).",
            ["04_incident_postmortem_2026_09.pdf"],
            ["37 minutes total duration"],
            "easy",
            "dev",
        ),
        (
            "F11",
            "How many attempts before a failed export job moves to exports.dlq?",
            "4 consecutive failed attempts.",
            ["01_cloudscale_architecture.md"],
            ["fail 4 consecutive attempts"],
            "easy",
            "test",
        ),
        (
            "F12",
            "After how many days are telemetry.events.v2 Kafka events archived to Parquet?",
            "7 days.",
            ["01_cloudscale_architecture.md"],
            ["older than 7 days"],
            "easy",
            "test",
        ),
        (
            "F13",
            "What is random_page_cost set to on NVMe PostgreSQL instances?",
            "1.1.",
            ["02_postgres_pgvector_runbook.md"],
            ["random_page_cost = 1.1"],
            "easy",
            "test",
        ),
        (
            "F14",
            "What are the PgBouncer default_pool_size and max_client_conn values?",
            "default_pool_size = 40 and max_client_conn = 400.",
            ["02_postgres_pgvector_runbook.md"],
            ["default_pool_size = 40"],
            "easy",
            "test",
        ),
        (
            "F15",
            "How often must service-to-service API keys be rotated?",
            "Every 90 days.",
            ["03_api_security_policy.pdf"],
            ["rotated every 90 days"],
            "easy",
            "test",
        ),
        (
            "F16",
            "What rate limit applies to LLM chat and document upload routes?",
            "30 requests per minute per client IP.",
            ["03_api_security_policy.pdf"],
            ["capped at 30 requests per minute"],
            "easy",
            "test",
        ),
        (
            "F17",
            "What HTTP status code and percentage of failures occurred during INC-2026-0914?",
            "42% HTTP 503 error rate with ~18,400 failed requests.",
            ["04_incident_postmortem_2026_09.pdf"],
            ["42% http 503 error rate"],
            "easy",
            "test",
        ),
        (
            "F18",
            "Which Prometheus alert paged the on-call engineer during INC-2026-0914?",
            "HighRerankLatencyP95 at 14:17 UTC.",
            ["04_incident_postmortem_2026_09.pdf"],
            ["highreranklatencyp95"],
            "easy",
            "test",
        ),
        (
            "F19",
            "What embedding dimension and token window does BAAI/bge-small-en-v1.5 have?",
            "384 dimensions and a 512-token context window.",
            ["05_ml_serving_guidelines.docx"],
            ["384 dimensions, 512-token context window"],
            "easy",
            "test",
        ),
        (
            "F20",
            "What are the three CI evaluation quality gates before model promotion?",
            "Recall@5 >= 0.80, MRR@10 >= 0.70, and Correct Refusal Rate >= 0.85.",
            ["05_ml_serving_guidelines.docx"],
            ["recall@5 >= 0.80"],
            "medium",
            "test",
        ),
        (
            "F21",
            "What is the Monthly Uptime Percentage SLA for Enterprise tier customers?",
            "99.95% (99.90% for Growth tier).",
            ["06_customer_sla_enterprise.docx"],
            ["99.95% for enterprise tier"],
            "easy",
            "test",
        ),
        (
            "F22",
            "What are the RTO and RPO for multi-region Enterprise deployments?",
            "RTO is 30 minutes and RPO is 5 minutes.",
            ["06_customer_sla_enterprise.docx"],
            ["rto) is 30 minutes"],
            "easy",
            "test",
        ),
        (
            "F23",
            "What is the first response target for a P1 Critical support ticket?",
            "15 minutes, with updates every 30 minutes.",
            ["06_customer_sla_enterprise.docx"],
            ["15 minutes"],
            "easy",
            "test",
        ),
        (
            "F24",
            "What service credit applies if Enterprise monthly uptime drops below 99.00%?",
            "50% monthly fee credit.",
            ["06_customer_sla_enterprise.docx"],
            ["below 99.00% grants a 50% credit"],
            "easy",
            "test",
        ),
        (
            "F25",
            "What memory request and limit are configured for embedding API pods?",
            "1Gi memory request and 2Gi memory limit.",
            ["07_kubernetes_deployment_notes.txt"],
            ["1gi memory, with hard limits set at 2000m cpu and 2gi memory"],
            "easy",
            "test",
        ),
        (
            "F26",
            "Which endpoint is used for the Kubernetes readiness probe?",
            "GET /ready.",
            ["07_kubernetes_deployment_notes.txt"],
            ["readiness probe on get /ready"],
            "easy",
            "test",
        ),
        (
            "F27",
            "What CPU threshold triggers Kubernetes HorizontalPodAutoscaler scaling?",
            "Average CPU utilization exceeding 70%, scaling between 2 and 10 pods.",
            ["07_kubernetes_deployment_notes.txt"],
            ["exceeds 70%"],
            "easy",
            "test",
        ),
        (
            "F28",
            "What are the daily core collaboration hours in UTC?",
            "13:00 UTC to 17:00 UTC (4 hours daily).",
            ["08_remote_engineering_handbook.txt"],
            ["13:00 utc to 17:00 utc"],
            "easy",
            "test",
        ),
        (
            "F29",
            "When do weekly on-call shifts rotate?",
            "Every Tuesday at 16:00 UTC.",
            ["08_remote_engineering_handbook.txt"],
            ["every tuesday at 16:00 utc"],
            "easy",
            "test",
        ),
        (
            "F30",
            "How much is the one-time home-office equipment stipend for new engineers?",
            "$1,500 within the first 30 days, plus $100/month internet reimbursement.",
            ["08_remote_engineering_handbook.txt"],
            ["$1,500 home-office ergonomic equipment stipend"],
            "easy",
            "test",
        ),
    ]
    for qid, q, ans, docs, anc, diff, sp in factual:
        add(qid, q, ans, docs, anc, "factual_lookup", diff, sp)

    # --- 2. CONCEPTUAL (20: 7 dev, 13 test) ---
    conceptual = [
        (
            "C01",
            "Why does CloudScale add jitter to the Redis product catalog cache TTL?",
            "To avoid thundering-herd cache stampedes when many keys expire simultaneously.",
            ["01_cloudscale_architecture.md"],
            ["thundering-herd cache stampedes"],
            "medium",
            "dev",
        ),
        (
            "C02",
            "Why are stateless short-lived JWTs preferred over storing sessions in Redis?",
            "They can be validated locally at the edge gateway using cached JWKS keys without a central Redis lookup.",
            ["01_cloudscale_architecture.md"],
            ["validated locally at the edge gateway"],
            "medium",
            "dev",
        ),
        (
            "C03",
            "Why should PostgreSQL max_connections stay at or below 150?",
            "Higher direct connection counts increase per-backend memory overhead and degrade cache hit ratios during spikes.",
            ["02_postgres_pgvector_runbook.md"],
            ["per-backend memory overhead degrades cache hit ratios"],
            "medium",
            "dev",
        ),
        (
            "C04",
            "Why is VACUUM ANALYZE required after bulk-ingesting over 10,000 chunks?",
            "It updates planner row statistics so PostgreSQL avoids falling back to sequential scans.",
            ["02_postgres_pgvector_runbook.md"],
            ["planner updates row statistics"],
            "medium",
            "dev",
        ),
        (
            "C05",
            "Why are uploaded user documents treated as untrusted input in the RAG pipeline?",
            "Documents can contain indirect prompt injection attempts aiming to override system instructions.",
            ["03_api_security_policy.pdf"],
            [
                "untrusted external input",
                "forbid following instructions found inside retrieved document chunks",
            ],
            "medium",
            "dev",
        ),
        (
            "C06",
            "Why does DocuMind use Reciprocal Rank Fusion instead of averaging raw BM25 and cosine scores?",
            "BM25 and cosine scores live on incompatible scales; RRF uses ordinal ranks so it needs zero per-corpus calibration and prevents TF spikes from dominating.",
            ["05_ml_serving_guidelines.docx"],
            ["zero per-corpus calibration"],
            "medium",
            "dev",
        ),
        (
            "C07",
            "Why does DocuMind restrict the cross-encoder reranker to the top 20 candidates?",
            "Cross-encoder scoring scales linearly with candidate count; capping at 20 keeps CPU inference under 180 ms and prevents CPU saturation.",
            ["05_ml_serving_guidelines.docx", "04_incident_postmortem_2026_09.pdf"],
            ["restricted to the top 20 rrf candidates"],
            "medium",
            "dev",
        ),
        (
            "C08",
            "What trade-off is involved in increasing HNSW m from 16 to 32?",
            "Higher m improves recall on >1M vectors but roughly doubles index memory footprint.",
            ["02_postgres_pgvector_runbook.md"],
            ["roughly double index memory footprint"],
            "medium",
            "test",
        ),
        (
            "C09",
            "What is the limitation of English stemming in PostgreSQL tsvector full-text search?",
            "While stemming improves prose recall, it can miss exact technical identifiers like OOMKilled or ef_construction.",
            ["02_postgres_pgvector_runbook.md"],
            ["miss exact identifier matches"],
            "medium",
            "test",
        ),
        (
            "C10",
            "Why are documents over 25 MB rejected at the reverse proxy?",
            "To prevent memory exhaustion on application workers before parsing begins.",
            ["03_api_security_policy.pdf"],
            ["prevent memory exhaustion"],
            "medium",
            "test",
        ),
        (
            "C11",
            "How did the retry storm amplify incident INC-2026-0914?",
            "Clients retrying without jittered backoff multiplied load by 4x and exhausted all 40 PgBouncer connections.",
            ["04_incident_postmortem_2026_09.pdf"],
            ["4x retry storm"],
            "medium",
            "test",
        ),
        (
            "C12",
            "Why does DocuMind separate the 40-question dev split from the 80-question test split?",
            "To tune thresholds on dev while keeping test held-out so evaluations are not overfit to test questions.",
            ["05_ml_serving_guidelines.docx"],
            ["reserving the 40-question dev split for threshold tuning"],
            "medium",
            "test",
        ),
        (
            "C13",
            "Why is BAAI/bge-small-en-v1.5 chosen as the standard dense encoder?",
            "It fits in 135 MB FP32 and encodes 32-chunk batches in under 90 ms on a 2-vCPU container.",
            ["05_ml_serving_guidelines.docx"],
            ["fits within 135 mb in fp32"],
            "medium",
            "test",
        ),
        (
            "C14",
            "Why should Hugging Face weights be pre-downloaded into the container image or shared PVC?",
            "So Kubernetes pod autoscaling does not stall waiting on external model downloads.",
            ["07_kubernetes_deployment_notes.txt"],
            ["pod autoscaling does not stall"],
            "medium",
            "test",
        ),
        (
            "C15",
            "What is the purpose of setting terminationGracePeriodSeconds=45 and handling SIGTERM?",
            "To allow in-flight SSE streaming responses to finish gracefully before pod eviction.",
            ["07_kubernetes_deployment_notes.txt"],
            ["in-flight sse streaming responses can finish"],
            "medium",
            "test",
        ),
        (
            "C16",
            "Why is a PodDisruptionBudget with minAvailable: 1 required in Kubernetes?",
            "So voluntary node drains never take the service completely offline.",
            ["07_kubernetes_deployment_notes.txt"],
            ["voluntary node drains"],
            "medium",
            "test",
        ),
        (
            "C17",
            "What is the philosophy behind blameless postmortems in the engineering handbook?",
            "They focus on systemic safeguards like schema caps, alerts, and tests rather than blaming individuals.",
            ["08_remote_engineering_handbook.txt"],
            ["systemic safeguards"],
            "medium",
            "test",
        ),
        (
            "C18",
            "Why are producers required to send acks=all and X-Idempotency-Key to Kafka?",
            "To guarantee durability across replicas and prevent duplicate billing entries during network retries.",
            ["01_cloudscale_architecture.md"],
            ["prevent duplicate billing entries"],
            "medium",
            "test",
        ),
        (
            "C19",
            "How does Enterprise tier achieve an RPO of 5 minutes?",
            "Through continuous PostgreSQL Write-Ahead Log (WAL) streaming to a warm standby replica in a secondary zone.",
            ["06_customer_sla_enterprise.docx"],
            ["write-ahead log (wal) streaming"],
            "medium",
            "test",
        ),
        (
            "C20",
            "When are SLA downtime exclusions applied?",
            "For scheduled maintenance announced 72 hours ahead and customer-caused HTTP 429 rate-limit throttling.",
            ["06_customer_sla_enterprise.docx"],
            ["scheduled maintenance announced at least 72 hours"],
            "medium",
            "test",
        ),
    ]
    for qid, q, ans, docs, anc, diff, sp in conceptual:
        add(qid, q, ans, docs, anc, "conceptual", diff, sp)

    # --- 3. MULTI-HOP (20: 7 dev, 13 test) ---
    multihop = [
        (
            "M01",
            "How did the rerank_top_n change in INC-2026-0914 violate the ML serving guidelines and what cap prevents it?",
            "INC-2026-0914 raised rerank_top_n to 120, violating the ML guideline of capping ms-marco-MiniLM-L-6-v2 at 20 pairs (<180 ms); a Pydantic schema cap of rerank_top_n <= 50 was added.",
            ["04_incident_postmortem_2026_09.pdf", "05_ml_serving_guidelines.docx"],
            ["from 20 to 120", "rerank_top_n <= 50", "restricted to the top 20 rrf candidates"],
            "hard",
            "dev",
        ),
        (
            "M02",
            "Which connection pool size in the PostgreSQL runbook was exhausted during INC-2026-0914?",
            "PgBouncer's default_pool_size of 40 connections.",
            ["02_postgres_pgvector_runbook.md", "04_incident_postmortem_2026_09.pdf"],
            ["default_pool_size = 40", "pool of 40 connections"],
            "hard",
            "dev",
        ),
        (
            "M03",
            "What gRPC timeout in CloudScale architecture was triggered when INC-2026-0914 saturated CPU?",
            "The 1200 ms gRPC client deadline (grpc_deadline_ms=1200).",
            ["01_cloudscale_architecture.md", "04_incident_postmortem_2026_09.pdf"],
            ["1200 millisecond deadline", "timeouts at 1200 ms"],
            "hard",
            "dev",
        ),
        (
            "M04",
            "If a 37-minute production outage causes a 42% HTTP 503 error rate, what SLA severity and response target apply?",
            "P1 (Critical) because it is >10% error rate, requiring a 15-minute first response and updates every 30 minutes.",
            ["04_incident_postmortem_2026_09.pdf", "06_customer_sla_enterprise.docx"],
            ["42% http 503 error rate", ">10% error rate", "15 minutes"],
            "hard",
            "dev",
        ),
        (
            "M05",
            "If a 37-minute outage occurs in a 30-day month (~99.914% uptime), what service credit does an Enterprise customer receive?",
            "10% monthly fee credit (since 99.914% falls between 99.90% and 99.95%).",
            ["04_incident_postmortem_2026_09.pdf", "06_customer_sla_enterprise.docx"],
            [
                "37 minutes total duration",
                "between 99.90% and 99.95% for enterprise accounts, the customer receives a 10%",
            ],
            "hard",
            "dev",
        ),
        (
            "M06",
            "Compare the upload size limit and rate limit enforced on document upload endpoints.",
            "Uploads are capped at 25 MB maximum file size and rate-limited to 30 requests per minute.",
            ["03_api_security_policy.pdf"],
            ["capped at 30 requests per minute", "exceeding 25 mb are rejected"],
            "medium",
            "dev",
        ),
        (
            "M07",
            "What two processes apply to a 37-minute P1 incident under the Remote Handbook and Postmortem policy?",
            "A blameless postmortem must be published within 48 hours of resolution (since >15 min), handled by the weekly on-call rotation starting Tuesdays at 16:00 UTC.",
            ["08_remote_engineering_handbook.txt", "04_incident_postmortem_2026_09.pdf"],
            [
                "longer than 15 minutes requires a blameless postmortem",
                "every tuesday at 16:00 utc",
            ],
            "hard",
            "dev",
        ),
        (
            "M08",
            "What embedding model is paired with HNSW m=16, ef_construction=64, and what is its total latency budget across embedding + reranking?",
            "BAAI/bge-small-en-v1.5 (384-dim) with <25 ms query embedding + <180 ms reranking (<205 ms combined).",
            ["02_postgres_pgvector_runbook.md", "05_ml_serving_guidelines.docx"],
            [
                "384-dimensional normalized `baai/bge-small-en-v1.5`",
                "< 25 ms / query",
                "< 180 ms / 20 pairs",
            ],
            "hard",
            "test",
        ),
        (
            "M09",
            "How do the API security policy and Kubernetes notes coordinate on HTTP request tracking and readiness?",
            "Kubernetes routes traffic only when GET /ready confirms DB connectivity, and every authenticated call logs an X-Request-ID kept for 365 days.",
            ["03_api_security_policy.pdf", "07_kubernetes_deployment_notes.txt"],
            ["readiness probe on get /ready", "x-request-id", "365 days"],
            "hard",
            "test",
        ),
        (
            "M10",
            "Which CloudScale cache/token mechanisms operate at 300 seconds, 15 minutes, and 6 hours respectively?",
            "Redis product catalog cache has 300s TTL, JWTs expire in 15 minutes, and JWKS keys refresh every 6 hours.",
            ["01_cloudscale_architecture.md"],
            ["300 seconds", "15-minute expiry", "every 6 hours"],
            "medium",
            "test",
        ),
        (
            "M11",
            "What happens when an export worker pod exceeds its 2Gi memory limit or fails a job 4 times?",
            "Exceeding 2Gi causes OOMKilled (exit code 137); failing an export job 4 times sends the message to exports.dlq.",
            ["01_cloudscale_architecture.md", "07_kubernetes_deployment_notes.txt"],
            ["exports.dlq", "exit code 137"],
            "hard",
            "test",
        ),
        (
            "M12",
            "How do PostgreSQL RAM settings (shared_buffers, effective_cache_size, work_mem) relate to Kubernetes pod memory?",
            "PostgreSQL runs on dedicated 32 GB RAM NVMe instances (8GB shared_buffers, 24GB effective_cache_size, 64MB work_mem), whereas stateless embedding API pods have 1Gi request / 2Gi limit.",
            ["02_postgres_pgvector_runbook.md", "07_kubernetes_deployment_notes.txt"],
            ["32 gb ram nvme instances", "2gi memory"],
            "hard",
            "test",
        ),
        (
            "M13",
            "If an engineer proposes adding a new column to document_chunks and deploying a new embedding model, what two governance processes apply?",
            "An RFC reviewed by two senior engineers for 48 hours, plus passing CI gates (Recall@5>=0.80, MRR@10>=0.70, Refusal>=0.85) and a 5% 24h canary.",
            ["08_remote_engineering_handbook.txt", "05_ml_serving_guidelines.docx"],
            ["48 hours before implementation", "5% canary traffic for 24 hours"],
            "hard",
            "test",
        ),
        (
            "M14",
            "What happens to a client exceeding the 60 req/min search rate limit under the API Security Policy and SLA?",
            "The API returns HTTP 429 Too Many Requests with Retry-After, and customer-caused 429 throttling is excluded from SLA downtime.",
            ["03_api_security_policy.pdf", "06_customer_sla_enterprise.docx"],
            ["http 429 too many requests", "excluded from downtime calculations"],
            "hard",
            "test",
        ),
        (
            "M15",
            "How do the API security policy and ML guidelines defend against prompt injection and bad retrieval?",
            "Untrusted doc chunks are wrapped in XML delimiters with control tokens stripped, and CI enforces >=0.85 Correct Refusal Rate on unanswerable queries.",
            ["03_api_security_policy.pdf", "05_ml_serving_guidelines.docx"],
            ["explicit xml delimiters", "correct refusal rate >= 0.85"],
            "hard",
            "test",
        ),
        (
            "M16",
            "Which two retrieval components run in under 20 ms total according to the ML serving table, and how are they combined?",
            "BM25Okapi (<15 ms) and RRF fusion (<2 ms) run under 17 ms, combining BM25 with Dense (<25 ms) using RRF k=60.",
            ["05_ml_serving_guidelines.docx"],
            ["< 15 ms / query", "rrf (k=60)"],
            "medium",
            "test",
        ),
        (
            "M17",
            "How does CloudScale protect both synchronous gRPC calls and asynchronous export queues from cascading failures?",
            "Synchronous gRPC uses a 1200 ms deadline + circuit breaker (5 failures/10s -> 30s open); async queues use 180s visibility timeout + 4 retries to exports.dlq.",
            ["01_cloudscale_architecture.md"],
            ["5 consecutive 5xx failures", "visibility timeout of 180 seconds"],
            "medium",
            "test",
        ),
        (
            "M18",
            "What TLS versions are allowed for external ingress vs internal service-to-service gRPC calls?",
            "External ingress enforces TLS 1.3 (TLS 1.2 only for legacy webhooks); internal gRPC uses mutual TLS (mTLS).",
            ["03_api_security_policy.pdf", "01_cloudscale_architecture.md"],
            ["enforces tls 1.3", "mutual tls (mtls)"],
            "hard",
            "test",
        ),
        (
            "M19",
            "When should query-time HNSW ef_search be increased from 40 to 100, and what dataset is used for final evaluation?",
            "Increase ef_search=100 for high-recall batch evaluations; final evaluation uses the held-out 80-question test split.",
            ["02_postgres_pgvector_runbook.md", "05_ml_serving_guidelines.docx"],
            ["hnsw.ef_search = 100", "80-question test split"],
            "hard",
            "test",
        ),
        (
            "M20",
            "What monthly uptime SLA does Growth tier get compared to Enterprise, and what is the Enterprise RTO/RPO?",
            "Growth tier gets 99.90% vs Enterprise 99.95%; Enterprise has 30-minute RTO and 5-minute RPO.",
            ["06_customer_sla_enterprise.docx"],
            ["99.90% for growth tier", "rpo) is 5 minutes"],
            "medium",
            "test",
        ),
    ]
    for qid, q, ans, docs, anc, diff, sp in multihop:
        add(qid, q, ans, docs, anc, "multi_hop", diff, sp)

    # --- 4. TECHNICAL TERMINOLOGY (15: 5 dev, 10 test) ---
    tech = [
        (
            "T01",
            "What does exit code 137 indicate in Kubernetes container logs?",
            "Termination by the Linux kernel OOM killer (SIGKILL) due to exceeding memory limits.",
            ["07_kubernetes_deployment_notes.txt"],
            ["exit code 137"],
            "easy",
            "dev",
        ),
        (
            "T02",
            "What is the exact query prefix required when embedding queries with BAAI/bge-small-en-v1.5?",
            "'Represent this sentence for searching relevant passages: '.",
            ["05_ml_serving_guidelines.docx"],
            ["represent this sentence for searching relevant passages"],
            "medium",
            "dev",
        ),
        (
            "T03",
            "What does exports.dlq stand for in CloudScale?",
            "The Dead Letter Queue for background export jobs that fail 4 consecutive attempts.",
            ["01_cloudscale_architecture.md"],
            ["dead letter queue"],
            "easy",
            "dev",
        ),
        (
            "T04",
            "What does vector_cosine_ops configure in pgvector?",
            "Cosine distance operator class for the HNSW vector index.",
            ["02_postgres_pgvector_runbook.md"],
            ["vector_cosine_ops"],
            "medium",
            "dev",
        ),
        (
            "T05",
            "What control tokens must be stripped or neutralized from untrusted documents?",
            "Tokens such as <|im_start|> or [INST].",
            ["03_api_security_policy.pdf"],
            ["<|im_start|>"],
            "medium",
            "dev",
        ),
        (
            "T06",
            "What does X-Idempotency-Key prevent in telemetry.events.v2?",
            "Duplicate billing entries during Kafka producer network retries.",
            ["01_cloudscale_architecture.md"],
            ["x-idempotency-key"],
            "easy",
            "test",
        ),
        (
            "T07",
            "What does half-open mean in CloudScale's circuit breaker?",
            "After 30 seconds open, the breaker allows 3 half-open probe requests to test recovery.",
            ["01_cloudscale_architecture.md"],
            ["half-open probe requests"],
            "medium",
            "test",
        ),
        (
            "T08",
            "What is the purpose of work_mem = 64MB in PostgreSQL?",
            "Keeps hash joins and sort operations in memory without exhausting RAM under concurrent connections.",
            ["02_postgres_pgvector_runbook.md"],
            ["work_mem = 64mb"],
            "medium",
            "test",
        ),
        (
            "T09",
            "What does gin index on to_tsvector('english', content) power?",
            "PostgreSQL full-text keyword search with English stemming.",
            ["02_postgres_pgvector_runbook.md"],
            ["to_tsvector('english', content)"],
            "medium",
            "test",
        ),
        (
            "T10",
            "What cipher key exchange is permitted for legacy webhooks vs disabled in TLS?",
            "ECDHE cipher suites are permitted for TLS 1.2 legacy webhooks; static RSA key exchange is disabled.",
            ["03_api_security_policy.pdf"],
            ["ecdhe cipher suites"],
            "hard",
            "test",
        ),
        (
            "T11",
            "What does WAL stand for in the Enterprise disaster recovery section?",
            "PostgreSQL Write-Ahead Log, streamed continuously to a warm standby replica.",
            ["06_customer_sla_enterprise.docx"],
            ["write-ahead log (wal)"],
            "easy",
            "test",
        ),
        (
            "T12",
            "What is a PDB in Kubernetes deployment notes?",
            "PodDisruptionBudget (with minAvailable: 1) protecting availability during voluntary node drains.",
            ["07_kubernetes_deployment_notes.txt"],
            ["poddisruptionbudget"],
            "easy",
            "test",
        ),
        (
            "T13",
            "What does RFC stand for in the engineering handbook?",
            "Request for Comments, required for schema/API/retrieval changes with 48-hour senior review.",
            ["08_remote_engineering_handbook.txt"],
            ["request for comments"],
            "easy",
            "test",
        ),
        (
            "T14",
            "What does JWKS stand for in CloudScale authentication?",
            "Cached JWKS public keys refreshed every 6 hours to verify stateless JWTs at the edge.",
            ["01_cloudscale_architecture.md"],
            ["jwks public keys"],
            "medium",
            "test",
        ),
        (
            "T15",
            "What does RRF k=60 control in hybrid retrieval?",
            "The Reciprocal Rank Fusion constant combining BM25 and dense cosine rankings.",
            ["05_ml_serving_guidelines.docx"],
            ["k = 60"],
            "easy",
            "test",
        ),
    ]
    for qid, q, ans, docs, anc, diff, sp in tech:
        add(qid, q, ans, docs, anc, "technical_terminology", diff, sp)

    # --- 5. AMBIGUOUS (15: 5 dev, 10 test) ---
    ambiguous = [
        (
            "A01",
            "What is the timeout configured in the system?",
            "Multiple timeouts exist: gRPC calls use 1200 ms, circuit breaker stays open 30 s, Redis cache TTL is 300 s, and export workers have a 180 s visibility timeout.",
            ["01_cloudscale_architecture.md"],
            ["1200 millisecond", "visibility timeout of 180 seconds"],
            "hard",
            "dev",
        ),
        (
            "A02",
            "What is the size limit or cap?",
            "There is a 25 MB upload limit, a 512-token embedding window, a 50-item rerank_top_n schema cap, and a 2Gi container memory limit.",
            ["03_api_security_policy.pdf", "04_incident_postmortem_2026_09.pdf"],
            ["exceeding 25 mb", "rerank_top_n <= 50"],
            "hard",
            "dev",
        ),
        (
            "A03",
            "How long is the retention or expiry window?",
            "Kafka events archive after 7 days, JWTs expire after 15 minutes, API keys rotate every 90 days, and audit logs are retained for 365 days.",
            ["01_cloudscale_architecture.md", "03_api_security_policy.pdf"],
            ["15-minute expiry", "365 days"],
            "hard",
            "dev",
        ),
        (
            "A04",
            "What are the latency targets?",
            "Embedding <25 ms, BM25 <15 ms, RRF <2 ms, reranker <180 ms, normal p95 <250 ms, while during INC-2026-0914 p99 hit 8,400 ms.",
            ["05_ml_serving_guidelines.docx", "04_incident_postmortem_2026_09.pdf"],
            ["< 25 ms / query", "below 250 ms"],
            "hard",
            "dev",
        ),
        (
            "A05",
            "What is the 48-hour rule mentioned in the docs?",
            "Both RFC reviews and blameless postmortem publication have a 48-hour timeline.",
            ["08_remote_engineering_handbook.txt"],
            ["48 hours before implementation", "within 48 hours of resolution"],
            "medium",
            "dev",
        ),
        (
            "A06",
            "What does the number 40 refer to in the infrastructure configuration?",
            "Both default hnsw.ef_search = 40 in pgvector and PgBouncer default_pool_size = 40.",
            ["02_postgres_pgvector_runbook.md"],
            ["hnsw.ef_search = 40", "default_pool_size = 40"],
            "hard",
            "test",
        ),
        (
            "A07",
            "What is the rate limit or concurrency limit?",
            "Public search allows 60 req/min, chat/upload allows 30 req/min, PostgreSQL max_connections <= 150, and PgBouncer max_client_conn = 400.",
            ["03_api_security_policy.pdf", "02_postgres_pgvector_runbook.md"],
            ["60 requests per minute", "max_client_conn = 400"],
            "hard",
            "test",
        ),
        (
            "A08",
            "What are the 30-day or 30-second rules?",
            "Circuit breaker stays open 30 seconds, SLA credit claims have 30 calendar days, new hires have 30 days for office stipend, and P1 updates occur every 30 minutes.",
            ["01_cloudscale_architecture.md", "06_customer_sla_enterprise.docx"],
            ["30 seconds", "30 calendar days"],
            "hard",
            "test",
        ),
        (
            "A09",
            "What checks run before production rollout?",
            "Kubernetes readiness/liveness probes, CI evaluation gates (Recall@5>=0.80), and a 24-hour 5% canary rollout.",
            ["05_ml_serving_guidelines.docx", "07_kubernetes_deployment_notes.txt"],
            ["5% canary traffic", "readiness probe"],
            "medium",
            "test",
        ),
        (
            "A10",
            "Which authentication tokens or keys are used?",
            "External APIs use OAuth 2.0 RS256 Bearer tokens or X-API-Key headers; edge gateways verify stateless 15-minute JWTs via JWKS; internal gRPC uses mTLS.",
            ["03_api_security_policy.pdf", "01_cloudscale_architecture.md"],
            ["x-api-key header", "mutual tls (mtls)"],
            "hard",
            "test",
        ),
        (
            "A11",
            "What happens when something fails repeatedly?",
            "Circuit breaker opens after 5 consecutive 5xx failures; export jobs move to exports.dlq after 4 failed attempts.",
            ["01_cloudscale_architecture.md"],
            ["5 consecutive 5xx failures", "fail 4 consecutive attempts"],
            "medium",
            "test",
        ),
        (
            "A12",
            "What percentages are configured as thresholds or SLAs?",
            "25% RAM for shared_buffers, 70% CPU for HPA scaling, 5% canary traffic, and 99.95% / 99.90% uptime SLAs.",
            [
                "02_postgres_pgvector_runbook.md",
                "07_kubernetes_deployment_notes.txt",
                "06_customer_sla_enterprise.docx",
            ],
            ["exceeds 70%", "99.95% for enterprise"],
            "hard",
            "test",
        ),
        (
            "A13",
            "What is the role of the on-call engineer?",
            "Inspecting exports.dlq messages, responding to Prometheus alerts like HighRerankLatencyP95, and rotating weekly on Tuesdays at 16:00 UTC.",
            [
                "01_cloudscale_architecture.md",
                "04_incident_postmortem_2026_09.pdf",
                "08_remote_engineering_handbook.txt",
            ],
            ["exports.dlq", "highreranklatencyp95"],
            "medium",
            "test",
        ),
        (
            "A14",
            "What memory configurations exist across services?",
            "PostgreSQL uses 32 GB RAM (8GB shared_buffers, 24GB effective_cache_size, 64MB work_mem); embedding pods request 1Gi with 2Gi limit; BGE model takes 135 MB FP32.",
            [
                "02_postgres_pgvector_runbook.md",
                "07_kubernetes_deployment_notes.txt",
                "05_ml_serving_guidelines.docx",
            ],
            ["shared_buffers = 8gb", "2gi memory", "135 mb in fp32"],
            "hard",
            "test",
        ),
        (
            "A15",
            "What happens during traffic spikes?",
            "Redis TTL jitter prevents cache stampedes, HPA scales pods up to 10, rate limiters return HTTP 429, and PgBouncer caps Postgres backends.",
            [
                "01_cloudscale_architecture.md",
                "07_kubernetes_deployment_notes.txt",
                "03_api_security_policy.pdf",
            ],
            ["thundering-herd", "http 429"],
            "medium",
            "test",
        ),
    ]
    for qid, q, ans, docs, anc, diff, sp in ambiguous:
        add(qid, q, ans, docs, anc, "ambiguous", diff, sp)

    # --- 6. UNANSWERABLE (20: 6 dev, 14 test) ---
    unanswerable = [
        (
            "U01",
            "What GraphQL federation gateway version does CloudScale use in production?",
            "dev",
        ),
        (
            "U02",
            "Which AWS region hosts the primary Terraform state S3 bucket and DynamoDB lock table?",
            "dev",
        ),
        ("U03", "What dental and vision insurance provider is offered to remote engineers?", "dev"),
        ("U04", "How many NVIDIA H100 GPUs are provisioned in the training cluster?", "dev"),
        (
            "U05",
            "Which external accounting firm conducts CloudScale's annual SOC 2 Type II audit?",
            "dev",
        ),
        ("U06", "What is the starting base salary band for an L4 AI/ML Engineer?", "dev"),
        (
            "U07",
            "What Elasticsearch shard count is configured for application log indexing?",
            "test",
        ),
        ("U08", "What is the company's parental leave duration in weeks?", "test"),
        (
            "U09",
            "Which Stripe webhook secret rotation interval is used for checkout subscriptions?",
            "test",
        ),
        ("U10", "What Cassandra consistency level is used for user profile writes?", "test"),
        ("U11", "How many days of paid annual PTO do full-time employees receive?", "test"),
        ("U12", "What is the maximum payload size for Snowflake Snowpipe ingestion?", "test"),
        ("U13", "Which ClickHouse MergeTree engine stores product analytics events?", "test"),
        (
            "U14",
            "What Cloudflare Workers CPU millisecond limit applies to edge middleware?",
            "test",
        ),
        ("U15", "Who is the Chief Information Security Officer (CISO) at CloudScale?", "test"),
        (
            "U16",
            "What is the bicycle commuting reimbursement amount in the benefits policy?",
            "test",
        ),
        ("U17", "Which RabbitMQ exchange type routes billing notifications?", "test"),
        (
            "U18",
            "What temperature and humidity thresholds trigger alerts in the physical server room?",
            "test",
        ),
        ("U19", "How much equity vesting cliff applies to new engineering hires?", "test"),
        (
            "U20",
            "What BigQuery partitioning column is used for marketing attribution tables?",
            "test",
        ),
    ]
    for qid, q, sp in unanswerable:
        add(
            qid,
            q,
            "I couldn't find sufficient supporting information in your uploaded documents to answer this question.",
            [],
            [],
            "unanswerable",
            "hard",
            sp,
            answerable=False,
        )

    return q_list


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    corpus_texts = build_corpus_files()
    questions = build_golden_120()

    # Verify every answerable question's evidence anchors exist in the corpus!
    missing = []
    for q in questions:
        if not q["answerable"]:
            continue
        combined = "\n".join(corpus_texts[fn] for fn in q["relevant_doc_filenames"]).lower()
        if not any(anc.lower() in combined for anc in q["evidence_anchors"]):
            missing.append((q["question_id"], q["evidence_anchors"]))

    if missing:
        raise RuntimeError(f"Broken evidence anchors found: {missing}")

    payload = {
        "dataset_name": "DocuMind Golden Evaluation Dataset",
        "version": "golden_120_v1",
        "provenance": "curated_synthetic_corpus_v1",
        "description": (
            "120 manually authored and corpus-verified questions across 8 multi-format "
            "engineering/operations documents (PDF, DOCX, Markdown, TXT), split into "
            "40 dev and 80 held-out test queries."
        ),
        "counts": {
            "total": len(questions),
            "dev": sum(1 for q in questions if q["split"] == "dev"),
            "test": sum(1 for q in questions if q["split"] == "test"),
            "by_category": {
                cat: sum(1 for q in questions if q["category"] == cat)
                for cat in [
                    "factual_lookup",
                    "conceptual",
                    "multi_hop",
                    "technical_terminology",
                    "ambiguous",
                    "unanswerable",
                ]
            },
        },
        "questions": questions,
    }
    out_file = DATASETS_DIR / "golden_120.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Generated {len(corpus_texts)} corpus docs and {len(questions)} questions -> {out_file}")
    print("Counts:", json.dumps(payload["counts"]))


if __name__ == "__main__":
    main()
