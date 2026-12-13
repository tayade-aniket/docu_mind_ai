"""Prometheus metrics registry for DocuMind AI."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

HTTP_REQUESTS_TOTAL = Counter(
    "documind_http_requests_total",
    "Total HTTP requests served",
    ["method", "path", "status"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "documind_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

QUERY_DURATION_SECONDS = Histogram(
    "documind_rag_query_duration_seconds",
    "End-to-end RAG query duration by retrieval strategy",
    ["strategy", "endpoint"],
    buckets=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)

TOKENS_TOTAL = Counter(
    "documind_tokens_total",
    "Total LLM tokens consumed",
    ["direction"],
)

ESTIMATED_COST_USD_TOTAL = Counter(
    "documind_estimated_cost_usd_total",
    "Cumulative estimated LLM inference cost in USD",
)

ABSTENTION_TOTAL = Counter(
    "documind_abstentions_total",
    "Number of queries where the system abstained due to weak evidence",
    ["strategy"],
)

PROMPT_INJECTION_DETECTED_TOTAL = Counter(
    "documind_prompt_injections_flagged_total",
    "Chunks flagged for suspicious prompt-injection patterns",
)

DOCUMENTS_INGESTED_TOTAL = Counter(
    "documind_documents_ingested_total",
    "Documents processed by ingestion status",
    ["status", "file_type"],
)


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
