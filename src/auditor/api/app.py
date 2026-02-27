"""
FastAPI application factory with lifespan management.

Startup:
  - Initialise structlog
  - Create upload directory
  - Connect to Qdrant and ensure all collections exist
  - Pre-build the LangGraph (compiles once, reused across all requests)

Shutdown:
  - Close Qdrant client

Middleware:
  - CORS
  - Request ID injection (for distributed tracing)
  - Structured request logging
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from auditor.api.routes import audit, documents, health
from auditor.config import get_settings
from auditor.logging_config import setup_logging
from auditor.vectorstore.client import ensure_collections_exist, get_qdrant_client

logger = structlog.get_logger(__name__)


# ---- Request logging middleware ----

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Injects a request_id into structlog context and logs each request."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        request_id = str(uuid.uuid4())[:8]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.monotonic()
        response = await call_next(request)
        duration_ms = round((time.monotonic() - start) * 1000, 1)

        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )

        response.headers["X-Request-ID"] = request_id
        return response


# ---- Lifespan ----

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage startup and shutdown of application resources."""
    settings = get_settings()

    # 1. Configure logging
    setup_logging(log_level=settings.log_level, environment=settings.environment)
    logger.info(
        "auditor_api_starting",
        environment=settings.environment,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
    )

    # 2. Create upload directory
    os.makedirs(settings.upload_dir, exist_ok=True)

    # 3. Initialise Qdrant: connect + ensure collections exist
    try:
        client = get_qdrant_client()
        await ensure_collections_exist(
            client,
            vector_size=settings.embedding_dimension,
            reset=False,
        )
        logger.info("qdrant_ready", host=settings.qdrant_host, port=settings.qdrant_port)
    except Exception as exc:
        logger.warning(
            "qdrant_startup_warning",
            error=str(exc),
            hint="Run 'docker compose up -d' then 'make seed' to initialise Qdrant",
        )

    # 4. Pre-warm the embedding model (sentence-transformers loads ~90MB on first use)
    if settings.embedding_provider == "sentence_transformers":
        try:
            from auditor.vectorstore.embeddings import get_embedding_provider
            emb = get_embedding_provider()
            await emb.embed_query("warm up")
            logger.info("embedding_model_warmed_up", model=settings.embedding_model)
        except Exception as exc:
            logger.warning("embedding_warmup_failed", error=str(exc))

    logger.info("auditor_api_ready", port=settings.api_port)

    yield  # --- Application runs here ---

    logger.info("auditor_api_shutting_down")


# ---- App factory ----

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    Called by uvicorn as: uvicorn auditor.api.app:create_app --factory
    """
    settings = get_settings()

    app = FastAPI(
        title="Legal & Financial Compliance Auditor API",
        description=(
            "Production-grade self-correcting document auditor powered by LangGraph. "
            "Detects compliance issues in contracts and financial statements via a "
            "cyclic AI agent with hallucination detection and automatic self-correction."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging
    app.add_middleware(RequestLoggingMiddleware)

    # Routers
    app.include_router(health.router)
    app.include_router(audit.router, prefix="/api/v1")
    app.include_router(documents.router, prefix="/api/v1")

    return app


# Needed for middleware type hint
from typing import Any  # noqa: E402
