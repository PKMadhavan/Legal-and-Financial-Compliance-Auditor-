"""
Health check endpoints.

GET /health  → liveness  (always 200 if app is running)
GET /ready   → readiness (503 if Qdrant unavailable)
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Response, status

from auditor.api.models.responses import HealthResponse
from auditor.config import get_settings
from auditor.vectorstore.client import get_qdrant_client, ping_qdrant

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
async def health_check() -> HealthResponse:
    """
    Liveness check — returns 200 if the application process is running.
    Does NOT check external dependencies.
    """
    settings = get_settings()
    return HealthResponse(
        status="ok",
        environment=settings.environment,
        qdrant_connected=True,  # don't block liveness on Qdrant
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        timestamp=datetime.utcnow(),
    )


@router.get("/ready", response_model=HealthResponse, summary="Readiness check")
async def readiness_check(response: Response) -> HealthResponse:
    """
    Readiness check — verifies Qdrant connectivity.
    Returns 503 if any dependency is unavailable.
    Used by Docker HEALTHCHECK and Kubernetes readiness probes.
    """
    settings = get_settings()

    client = get_qdrant_client()
    qdrant_ok = await ping_qdrant(client)

    overall = "ok" if qdrant_ok else "degraded"
    if not qdrant_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=overall,
        environment=settings.environment,
        qdrant_connected=qdrant_ok,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        timestamp=datetime.utcnow(),
    )
