"""Async SQLAlchemy engine, session lifecycle, and DB health checks.

Supports both PostgreSQL (+ pgvector) in Docker/production and SQLite locally
so contributors can run the full stack and test suite without Docker.
"""

from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine(settings: Settings | None = None) -> AsyncEngine:
    global _engine
    if _engine is None:
        cfg = settings or get_settings()
        cfg.ensure_directories()
        connect_args = {"check_same_thread": False} if cfg.database_url.startswith("sqlite") else {}
        pool_kwargs = (
            {}
            if cfg.database_url.startswith("sqlite")
            else {"pool_size": 10, "max_overflow": 20, "pool_pre_ping": True}
        )
        _engine = create_async_engine(
            cfg.database_url,
            echo=False,
            connect_args=connect_args,
            **pool_kwargs,
        )
    return _engine


def get_session_factory(settings: Settings | None = None) -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(settings),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


def reset_engine() -> None:
    """Used by tests when overriding DATABASE_URL."""
    global _engine, _session_factory
    _engine = None
    _session_factory = None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    factory = get_session_factory()
    async with factory() as session:
        yield session


async def init_db(settings: Settings | None = None) -> None:
    """Create tables (and pgvector extension + HNSW/GIN indexes on Postgres)."""
    # Import models here so Base.metadata is populated before create_all
    from app.models import entities  # noqa: F401

    cfg = settings or get_settings()
    engine = get_engine(cfg)
    async with engine.begin() as conn:
        if cfg.is_postgres:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        if cfg.is_postgres:
            # HNSW index gives fast approximate cosine similarity at scale without
            # requiring an explicit training step like IVFFlat.
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_chunks_content_tsv "
                    "ON document_chunks USING gin (to_tsvector('english', content))"
                )
            )


async def check_db_health() -> bool:
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return False
