"""End-to-end RAG orchestration: retrieval -> guardrails -> generation -> citations -> logging."""

import json
import time
import uuid
from collections.abc import AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, request_id_ctx
from app.generation.llm import BaseLLMProvider, get_llm_provider
from app.models.entities import ChatMessage, Conversation, QueryLog
from app.monitoring.metrics import (
    ABSTENTION_TOTAL,
    ESTIMATED_COST_USD_TOTAL,
    PROMPT_INJECTION_DETECTED_TOTAL,
    QUERY_DURATION_SECONDS,
    TOKENS_TOTAL,
)
from app.reliability.guardrails import (
    ABSTENTION_MESSAGE,
    assess_evidence,
    detect_prompt_injection,
    verify_citations_and_faithfulness,
)
from app.retrieval.bm25 import RankedCandidate
from app.retrieval.hybrid import RetrievalPipeline
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.retrieval import RetrievalTimings, RetrievedChunkOut

logger = get_logger(__name__)


def estimate_cost_usd(
    settings: Settings,
    input_tokens: int,
    output_tokens: int,
    query_tokens: int = 0,
) -> float:
    """Compute traceable query cost based on configured provider pricing.

    Local grounded generation incurs $0.00 in external LLM API fees; local
    sentence-transformer embeddings also incur $0.00 API fees.
    """
    if settings.llm_provider != "openai_compatible" or not settings.llm_api_key:
        return 0.0
    in_cost = (input_tokens / 1_000_000.0) * settings.llm_input_cost_per_1m
    out_cost = (output_tokens / 1_000_000.0) * settings.llm_output_cost_per_1m
    emb_cost = (query_tokens / 1_000_000.0) * settings.embedding_cost_per_1m
    return round(in_cost + out_cost + emb_cost, 8)


def to_retrieved_chunk_out(cand: RankedCandidate) -> RetrievedChunkOut:
    flagged = detect_prompt_injection(cand.chunk.content)
    if flagged:
        PROMPT_INJECTION_DETECTED_TOTAL.inc()
        logger.warning(
            "Potential prompt injection pattern detected in chunk %s (%s)",
            cand.chunk.chunk_id,
            cand.chunk.document_filename,
        )
    return RetrievedChunkOut(
        chunk_id=cand.chunk.chunk_id,
        document_id=cand.chunk.document_id,
        document_filename=cand.chunk.document_filename,
        chunk_index=cand.chunk.chunk_index,
        content=cand.chunk.content,
        page_number=cand.chunk.page_number,
        section_heading=cand.chunk.section_heading,
        bm25_score=round(cand.bm25_score, 4) if cand.bm25_score is not None else None,
        bm25_rank=cand.bm25_rank,
        dense_score=round(cand.dense_score, 4) if cand.dense_score is not None else None,
        dense_rank=cand.dense_rank,
        rrf_score=round(cand.rrf_score, 5) if cand.rrf_score is not None else None,
        rerank_score=round(cand.rerank_score, 4) if cand.rerank_score is not None else None,
        final_score=round(cand.final_score, 4),
        prompt_injection_flagged=flagged,
    )


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        retrieval_pipeline: RetrievalPipeline | None = None,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retrieval_pipeline = retrieval_pipeline or RetrievalPipeline(self.settings)
        self.llm_provider = llm_provider or get_llm_provider(self.settings)

    async def _get_or_create_conversation(
        self,
        db: AsyncSession,
        conversation_id: str | None,
        first_question: str,
    ) -> tuple[Conversation, list[tuple[str, str]]]:
        if conversation_id:
            conv = await db.get(Conversation, conversation_id)
            if conv is not None:
                msgs = (
                    await db.scalars(
                        select(ChatMessage)
                        .where(ChatMessage.conversation_id == conv.id)
                        .order_by(ChatMessage.created_at)
                    )
                ).all()
                history = [(m.role, m.content) for m in msgs]
                return conv, history

        conv = Conversation(
            id=conversation_id or str(uuid.uuid4()),
            title=first_question[:80],
        )
        db.add(conv)
        await db.commit()
        await db.refresh(conv)
        return conv, []

    async def answer_question(self, db: AsyncSession, req: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        conv, history = await self._get_or_create_conversation(
            db, req.conversation_id, req.question
        )

        candidates, timings = await self.retrieval_pipeline.retrieve(
            db=db,
            query=req.question,
            strategy=req.strategy,
            top_k=req.top_k,
            rrf_k=self.settings.rrf_k,
            rerank_top_n=self.settings.reranker_top_n,
            document_ids=req.document_ids,
        )
        retrieved_out = [to_retrieved_chunk_out(c) for c in candidates]
        assessment = assess_evidence(
            req.question,
            candidates,
            min_evidence_score=self.settings.min_evidence_score,
            min_lexical_overlap=self.settings.min_lexical_overlap_for_answer,
        )

        abstained = False
        abstention_reason: str | None = None
        in_tok = 0
        out_tok = 0
        gen_ms = 0.0
        ttft_ms: float | None = None

        if not assessment.sufficient:
            abstained = True
            abstention_reason = assessment.reason
            final_answer = ABSTENTION_MESSAGE
            citations = []
            stripped = 0
            faithfulness = 1.0
        else:
            llm_res = await self.llm_provider.generate(
                question=req.question,
                candidates=candidates,
                history=history,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
            in_tok = llm_res.input_tokens
            out_tok = llm_res.output_tokens
            gen_ms = llm_res.generation_ms
            ttft_ms = llm_res.ttft_ms

            if "[INSUFFICIENT_EVIDENCE]" in llm_res.text:
                abstained = True
                abstention_reason = "llm_insufficient_evidence"
                final_answer = ABSTENTION_MESSAGE
                citations = []
                stripped = 0
                faithfulness = 1.0
            else:
                verified = verify_citations_and_faithfulness(llm_res.text, candidates)
                final_answer = verified.answer
                citations = verified.citations
                stripped = verified.invalid_citations_stripped
                faithfulness = verified.faithfulness_score

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cost_usd = estimate_cost_usd(self.settings, in_tok, out_tok, len(req.question.split()))

        msg_id = await self._persist_turn_and_telemetry(
            db=db,
            conv=conv,
            question=req.question,
            answer=final_answer,
            strategy=req.strategy,
            abstained=abstained,
            citations=[c.model_dump() for c in citations],
            retrieved_chunks=[r.model_dump() for r in retrieved_out],
            timings=timings,
            gen_ms=gen_ms,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            in_tok=in_tok,
            out_tok=out_tok,
            cost_usd=cost_usd,
            endpoint="/chat",
        )

        return ChatResponse(
            conversation_id=conv.id,
            message_id=msg_id,
            question=req.question,
            answer=final_answer,
            abstained=abstained,
            abstention_reason=abstention_reason,
            strategy=req.strategy,
            citations=citations,
            invalid_citations_stripped=stripped,
            retrieved_chunks=retrieved_out,
            faithfulness_score=faithfulness,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
            latency_ms=total_ms,
            ttft_ms=ttft_ms,
            llm_provider=self.settings.llm_provider,
            llm_model=(
                self.settings.llm_model
                if self.settings.llm_provider == "openai_compatible" and self.settings.llm_api_key
                else "local-grounded-extractive"
            ),
        )

    async def stream_question(self, db: AsyncSession, req: ChatRequest) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) for retrieval, tokens, citations, and metrics."""
        t0 = time.perf_counter()
        conv, history = await self._get_or_create_conversation(
            db, req.conversation_id, req.question
        )

        candidates, timings = await self.retrieval_pipeline.retrieve(
            db=db,
            query=req.question,
            strategy=req.strategy,
            top_k=req.top_k,
            rrf_k=self.settings.rrf_k,
            rerank_top_n=self.settings.reranker_top_n,
            document_ids=req.document_ids,
        )
        retrieved_out = [to_retrieved_chunk_out(c) for c in candidates]
        yield _sse_event(
            "retrieval",
            {
                "conversation_id": conv.id,
                "strategy": req.strategy,
                "timings": timings.model_dump(),
                "chunks": [r.model_dump() for r in retrieved_out],
            },
        )

        assessment = assess_evidence(
            req.question,
            candidates,
            min_evidence_score=self.settings.min_evidence_score,
            min_lexical_overlap=self.settings.min_lexical_overlap_for_answer,
        )

        abstained = False
        abstention_reason: str | None = None
        in_tok = 0
        out_tok = 0
        gen_ms = 0.0
        ttft_ms: float | None = None

        if not assessment.sufficient:
            abstained = True
            abstention_reason = assessment.reason
            final_answer = ABSTENTION_MESSAGE
            citations = []
            stripped = 0
            faithfulness = 1.0
            yield _sse_event("token", {"content": ABSTENTION_MESSAGE})
        else:
            raw_text = ""
            async for ev in self.llm_provider.stream(
                question=req.question,
                candidates=candidates,
                history=history,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ):
                if ev["type"] == "token":
                    yield _sse_event("token", {"content": ev["content"]})
                elif ev["type"] == "final":
                    res = ev["result"]
                    raw_text = res.text
                    in_tok = res.input_tokens
                    out_tok = res.output_tokens
                    gen_ms = res.generation_ms
                    ttft_ms = res.ttft_ms

            if "[INSUFFICIENT_EVIDENCE]" in raw_text or raw_text.strip() == ABSTENTION_MESSAGE:
                abstained = True
                abstention_reason = "llm_insufficient_evidence"
                final_answer = ABSTENTION_MESSAGE
                citations = []
                stripped = 0
                faithfulness = 1.0
            else:
                verified = verify_citations_and_faithfulness(raw_text, candidates)
                final_answer = verified.answer
                citations = verified.citations
                stripped = verified.invalid_citations_stripped
                faithfulness = verified.faithfulness_score

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cost_usd = estimate_cost_usd(self.settings, in_tok, out_tok, len(req.question.split()))

        msg_id = await self._persist_turn_and_telemetry(
            db=db,
            conv=conv,
            question=req.question,
            answer=final_answer,
            strategy=req.strategy,
            abstained=abstained,
            citations=[c.model_dump() for c in citations],
            retrieved_chunks=[r.model_dump() for r in retrieved_out],
            timings=timings,
            gen_ms=gen_ms,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            in_tok=in_tok,
            out_tok=out_tok,
            cost_usd=cost_usd,
            endpoint="/chat/stream",
        )

        yield _sse_event(
            "citations",
            {
                "abstained": abstained,
                "abstention_reason": abstention_reason,
                "citations": [c.model_dump() for c in citations],
                "invalid_citations_stripped": stripped,
                "faithfulness_score": faithfulness,
            },
        )
        yield _sse_event(
            "metrics",
            {
                "conversation_id": conv.id,
                "message_id": msg_id,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": cost_usd,
                "latency_ms": total_ms,
                "ttft_ms": ttft_ms,
            },
        )
        yield _sse_event("done", {"message_id": msg_id, "answer": final_answer})

    async def _persist_turn_and_telemetry(
        self,
        db: AsyncSession,
        conv: Conversation,
        question: str,
        answer: str,
        strategy: str,
        abstained: bool,
        citations: list[dict],
        retrieved_chunks: list[dict],
        timings: RetrievalTimings,
        gen_ms: float,
        ttft_ms: float | None,
        total_ms: float,
        in_tok: int,
        out_tok: int,
        cost_usd: float,
        endpoint: str,
    ) -> str:
        user_msg = ChatMessage(
            id=str(uuid.uuid4()),
            conversation_id=conv.id,
            role="user",
            content=question,
        )
        assistant_msg = ChatMessage(
            id=str(uuid.uuid4()),
            conversation_id=conv.id,
            role="assistant",
            content=answer,
            retrieval_method=strategy,
            abstained=abstained,
            citations_json=citations,
            retrieved_chunks_json=retrieved_chunks,
            latency_ms=total_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
        )
        db.add(user_msg)
        db.add(assistant_msg)
        db.add(
            QueryLog(
                id=str(uuid.uuid4()),
                request_id=request_id_ctx.get("-"),
                endpoint=endpoint,
                query_text=question[:500],
                retrieval_method=strategy,
                embedding_ms=timings.embedding_ms,
                retrieval_ms=round(timings.bm25_ms + timings.dense_ms + timings.fusion_ms, 2),
                rerank_ms=timings.rerank_ms,
                generation_ms=round(gen_ms, 2),
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost_usd,
                abstained=abstained,
            )
        )
        await db.commit()

        QUERY_DURATION_SECONDS.labels(strategy=strategy, endpoint=endpoint).observe(
            total_ms / 1000.0
        )
        TOKENS_TOTAL.labels(direction="input").inc(in_tok)
        TOKENS_TOTAL.labels(direction="output").inc(out_tok)
        ESTIMATED_COST_USD_TOTAL.inc(cost_usd)
        if abstained:
            ABSTENTION_TOTAL.labels(strategy=strategy).inc()

        return assistant_msg.id


def _sse_event(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
