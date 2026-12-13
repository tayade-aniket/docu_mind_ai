"""Hybrid retrieval endpoint for searching chunks and inspecting stage scores."""

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import limiter, verify_api_key
from app.database.session import get_db
from app.generation.service import to_retrieved_chunk_out
from app.retrieval.hybrid import RetrievalPipeline
from app.schemas.retrieval import SearchRequest, SearchResponse

router = APIRouter(tags=["Retrieval"], dependencies=[Depends(verify_api_key)])


@router.post("/search", response_model=SearchResponse)
@limiter.limit("60/minute")
async def search_documents(
    request: Request,
    body: SearchRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SearchResponse:
    pipeline = RetrievalPipeline(settings)
    candidates, timings = await pipeline.retrieve(
        db=db,
        query=body.query,
        strategy=body.strategy,
        top_k=body.top_k,
        rrf_k=body.rrf_k,
        rerank_top_n=body.rerank_top_n,
        document_ids=body.document_ids,
    )
    return SearchResponse(
        query=body.query,
        strategy=body.strategy,
        results=[to_retrieved_chunk_out(c) for c in candidates],
        timings=timings,
    )
