"""Health, readiness, Prometheus metrics, and system observability endpoints."""

from datetime import UTC, datetime

import numpy as np
from fastapi import APIRouter, Depends, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.session import check_db_health, get_db
from app.embeddings.service import get_embedding_service
from app.models.entities import Document, DocumentChunk, QueryLog
from app.monitoring.metrics import metrics_payload
from app.reranking.cross_encoder import get_reranker
from app.schemas.common import (
    HealthResponse,
    LatencySummary,
    ReadinessResponse,
    SystemStatsResponse,
)

router = APIRouter(tags=["System & Observability"])


@router.get("/", include_in_schema=False)
async def root(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
    }


@router.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(UTC),
    )


@router.get("/ready", response_model=ReadinessResponse)
async def ready(settings: Settings = Depends(get_settings)) -> ReadinessResponse:
    db_ok = await check_db_health()
    emb = get_embedding_service()
    reranker = get_reranker(settings)
    return ReadinessResponse(
        ready=db_ok,
        database="ok" if db_ok else "unreachable",
        embedding_model=settings.embedding_model,
        embedding_loaded=emb.is_loaded(),
        reranker_model=settings.reranker_model,
        reranker_loaded=reranker.is_loaded(),
        llm_provider=settings.llm_provider,
    )


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    payload, content_type = metrics_payload()
    return Response(content=payload, media_type=content_type)


@router.get("/system/stats", response_model=SystemStatsResponse)
async def system_stats(db: AsyncSession = Depends(get_db)) -> SystemStatsResponse:
    docs_total = await db.scalar(select(func.count(Document.id))) or 0
    docs_ready = (
        await db.scalar(select(func.count(Document.id)).where(Document.status == "ready")) or 0
    )
    docs_failed = (
        await db.scalar(select(func.count(Document.id)).where(Document.status == "failed")) or 0
    )
    chunks_total = await db.scalar(select(func.count(DocumentChunk.id))) or 0

    logs = (
        await db.scalars(select(QueryLog).order_by(QueryLog.created_at.desc()).limit(500))
    ).all()

    if not logs:
        return SystemStatsResponse(
            documents_total=docs_total,
            documents_ready=docs_ready,
            documents_failed=docs_failed,
            chunks_total=chunks_total,
        )

    totals = np.asarray([q.total_ms for q in logs], dtype=np.float64)
    ttfts = [q.ttft_ms for q in logs if q.ttft_ms is not None]
    abstained_cnt = sum(1 for q in logs if q.abstained)

    return SystemStatsResponse(
        documents_total=docs_total,
        documents_ready=docs_ready,
        documents_failed=docs_failed,
        chunks_total=chunks_total,
        queries_total=len(logs),
        abstention_rate=round(abstained_cnt / len(logs), 4),
        total_input_tokens=sum(q.input_tokens for q in logs),
        total_output_tokens=sum(q.output_tokens for q in logs),
        total_estimated_cost_usd=round(sum(q.estimated_cost_usd for q in logs), 6),
        latency=LatencySummary(
            count=len(logs),
            p50_ms=round(float(np.percentile(totals, 50)), 2),
            p95_ms=round(float(np.percentile(totals, 95)), 2),
            avg_embedding_ms=round(sum(q.embedding_ms for q in logs) / len(logs), 2),
            avg_retrieval_ms=round(sum(q.retrieval_ms for q in logs) / len(logs), 2),
            avg_rerank_ms=round(sum(q.rerank_ms for q in logs) / len(logs), 2),
            avg_generation_ms=round(sum(q.generation_ms for q in logs) / len(logs), 2),
            avg_ttft_ms=round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
        ),
        recent_queries=[
            {
                "request_id": q.request_id,
                "endpoint": q.endpoint,
                "query_text": q.query_text,
                "retrieval_method": q.retrieval_method,
                "total_ms": q.total_ms,
                "input_tokens": q.input_tokens,
                "output_tokens": q.output_tokens,
                "estimated_cost_usd": q.estimated_cost_usd,
                "abstained": q.abstained,
                "created_at": q.created_at.isoformat(),
            }
            for q in logs[:20]
        ],
    )
