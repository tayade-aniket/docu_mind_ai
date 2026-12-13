"""Seed the DocuMind database with the 8 multi-format evaluation documents."""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
for p in (str(ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import DuplicateDocumentError  # noqa: E402
from app.database.session import get_session_factory, init_db  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402


async def seed() -> None:
    settings = get_settings()
    await init_db(settings)
    corpus_dir = ROOT / "evaluation" / "corpus"
    service = IngestionService(settings)
    factory = get_session_factory(settings)

    async with factory() as db:
        for path in sorted(corpus_dir.iterdir()):
            if not path.is_file():
                continue
            try:
                doc = await service.ingest_upload(
                    db=db,
                    filename=path.name,
                    raw_bytes=path.read_bytes(),
                )
                print(f"[OK] {doc.filename} -> {doc.chunk_count} chunks ({doc.page_count} pages)")
            except DuplicateDocumentError:
                print(f"[SKIP] {path.name} already indexed")


if __name__ == "__main__":
    asyncio.run(seed())
