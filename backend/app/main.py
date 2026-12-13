"""FastAPI application entrypoint with lifespan init, middleware, and versioned routing."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.routes import chat, documents, evaluation, health, search
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.core.security import RequestIDMiddleware, limiter
from app.database.session import init_db
from app.monitoring.metrics import HTTP_REQUEST_DURATION_SECONDS, HTTP_REQUESTS_TOTAL

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s)", settings.app_name, settings.app_env)
    await init_db(settings)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    app = FastAPI(
        title="DocuMind AI API",
        version=settings.app_version,
        description=(
            "Evaluation-driven Document Intelligence & Hybrid RAG Platform "
            "(BM25 + pgvector Dense + RRF + Cross-Encoder Reranking)."
        ),
        lifespan=lifespan,
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    register_exception_handlers(app)

    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def prometheus_http_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        # Normalize path to avoid cardinality explosion on UUIDs
        route = request.scope.get("route")
        path_label = route.path if route else request.url.path
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method, path=path_label, status=str(response.status_code)
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(method=request.method, path=path_label).observe(
            elapsed
        )
        return response

    # Root health/metrics & documented Section 9 paths
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(chat.router)
    app.include_router(evaluation.router)

    # Versioned /api/v1 routes for frontend and API clients
    v1 = settings.api_v1_prefix
    app.include_router(health.router, prefix=v1, include_in_schema=False)
    app.include_router(documents.router, prefix=v1, include_in_schema=False)
    app.include_router(search.router, prefix=v1, include_in_schema=False)
    app.include_router(chat.router, prefix=v1, include_in_schema=False)
    app.include_router(evaluation.router, prefix=v1, include_in_schema=False)

    return app


app = create_app()
