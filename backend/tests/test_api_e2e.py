"""End-to-end API integration tests (upload, dedup, search, chat, SSE stream, delete)."""

import httpx
import pytest


@pytest.mark.asyncio
async def test_health_ready_and_metrics(test_client: httpx.AsyncClient):
    root = await test_client.get("/")
    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"

    fav = await test_client.get("/favicon.ico")
    assert fav.status_code == 204

    h = await test_client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    r = await test_client.get("/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True

    m = await test_client.get("/metrics")
    assert m.status_code == 200
    assert "documind_http_requests_total" in m.text


@pytest.mark.asyncio
async def test_full_rag_lifecycle(test_client: httpx.AsyncClient):
    content = (
        b"# Service Architecture\n\n"
        b"The DocuMind gateway enforces a 1200 millisecond gRPC deadline and rotates API keys every 90 days.\n\n"
        b"PgBouncer runs in transaction pooling mode with default_pool_size set to 40.\n"
    )
    up = await test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("arch.md", content, "text/markdown")},
    )
    assert up.status_code == 201, up.text
    doc = up.json()
    doc_id = doc["id"]
    assert doc["status"] == "ready"
    assert doc["chunk_count"] >= 1

    # Duplicate upload should return 409
    dup = await test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("arch_copy.md", content, "text/markdown")},
    )
    assert dup.status_code == 409

    # Hybrid search
    sr = await test_client.post(
        "/api/v1/search",
        json={"query": "PgBouncer default_pool_size", "strategy": "hybrid_rerank", "top_k": 3},
    )
    assert sr.status_code == 200
    assert len(sr.json()["results"]) >= 1

    # Grounded Chat
    ch = await test_client.post(
        "/api/v1/chat",
        json={
            "question": "What is PgBouncer default_pool_size set to?",
            "strategy": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert ch.status_code == 200
    body = ch.json()
    assert body["abstained"] is False
    assert "40" in body["answer"]
    assert len(body["citations"]) >= 1

    # Unanswerable query -> abstention
    abs_resp = await test_client.post(
        "/api/v1/chat",
        json={
            "question": "What dental insurance provider does the company offer?",
            "strategy": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert abs_resp.status_code == 200
    assert abs_resp.json()["abstained"] is True

    # SSE Streaming Chat
    stream_resp = await test_client.post(
        "/api/v1/chat/stream",
        json={
            "question": "How often are API keys rotated?",
            "strategy": "hybrid",
            "top_k": 3,
        },
    )
    assert stream_resp.status_code == 200
    assert "event: retrieval" in stream_resp.text
    assert "event: citations" in stream_resp.text
    assert "event: done" in stream_resp.text

    # Reindex & Delete
    reidx = await test_client.post(
        f"/api/v1/documents/{doc_id}/reindex",
        json={"chunk_size": 250, "chunk_overlap": 40, "chunking_strategy": "recursive"},
    )
    assert reidx.status_code == 200

    delete_resp = await test_client.delete(f"/api/v1/documents/{doc_id}")
    assert delete_resp.status_code == 204
