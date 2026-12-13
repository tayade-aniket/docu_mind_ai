"""Shared pytest fixtures using an isolated temporary SQLite database."""

import os
from pathlib import Path

import httpx
import pytest_asyncio

# Configure deterministic mock embeddings for fast unit/API tests before importing app
os.environ.setdefault("EMBEDDING_PROVIDER", "mock")
os.environ.setdefault("LLM_PROVIDER", "local_grounded")
os.environ.setdefault("APP_ENV", "test")

from app.core.config import get_settings  # noqa: E402
from app.database.session import get_engine, init_db, reset_engine  # noqa: E402
from app.embeddings.service import reset_embedding_service  # noqa: E402
from app.main import create_app  # noqa: E402
from app.reranking.cross_encoder import reset_reranker  # noqa: E402


@pytest_asyncio.fixture
async def test_client(tmp_path: Path):
    db_file = tmp_path / "test_documind.db"
    upload_dir = tmp_path / "uploads"
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_file}"
    os.environ["UPLOAD_DIR"] = str(upload_dir)
    os.environ["EMBEDDING_PROVIDER"] = "mock"
    os.environ["LLM_PROVIDER"] = "local_grounded"

    get_settings.cache_clear()
    reset_engine()
    reset_embedding_service()
    reset_reranker()

    settings = get_settings()
    await init_db(settings)
    app = create_app()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    await get_engine().dispose()
    get_settings.cache_clear()
    reset_engine()
