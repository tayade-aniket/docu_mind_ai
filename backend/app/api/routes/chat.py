"""RAG Q&A, SSE streaming chat, and conversation history endpoints."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.core.security import limiter, verify_api_key
from app.database.session import get_db
from app.generation.service import RAGService
from app.models.entities import ChatMessage, Conversation
from app.schemas.chat import ChatMessageOut, ChatRequest, ChatResponse, CitationOut, ConversationOut

router = APIRouter(tags=["Chat & RAG"], dependencies=[Depends(verify_api_key)])


@router.post("/chat", response_model=ChatResponse)
@limiter.limit("30/minute")
async def chat(
    request: Request,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    service = RAGService(settings)
    return await service.answer_question(db, body)


@router.post("/chat/stream")
@limiter.limit("30/minute")
async def chat_stream(
    request: Request,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    service = RAGService(settings)
    return StreamingResponse(
        service.stream_question(db, body),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(db: AsyncSession = Depends(get_db)) -> list[ConversationOut]:
    convs = (
        await db.scalars(select(Conversation).order_by(Conversation.updated_at.desc()).limit(30))
    ).all()
    return [
        ConversationOut(
            id=c.id,
            title=c.title,
            created_at=c.created_at,
            updated_at=c.updated_at,
            messages=[],
        )
        for c in convs
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
) -> ConversationOut:
    conv = await db.get(Conversation, conversation_id)
    if conv is None:
        raise ResourceNotFoundError("Conversation", conversation_id)
    msgs = (
        await db.scalars(
            select(ChatMessage)
            .where(ChatMessage.conversation_id == conv.id)
            .order_by(ChatMessage.created_at)
        )
    ).all()
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[
            ChatMessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                retrieval_method=m.retrieval_method,
                abstained=m.abstained,
                citations=[CitationOut(**c) for c in (m.citations_json or [])],
                latency_ms=m.latency_ms,
                input_tokens=m.input_tokens,
                output_tokens=m.output_tokens,
                estimated_cost_usd=m.estimated_cost_usd,
                created_at=m.created_at,
            )
            for m in msgs
        ],
    )
