"""
Pydantic response models for all FastAPI endpoints.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AuditJobResponse(BaseModel):
    """Returned immediately after submitting an async audit job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: datetime
    message: str = "Audit job submitted successfully"


class AuditResultResponse(BaseModel):
    """Returned when polling for job status or after a synchronous run."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    result: Optional[dict[str, Any]] = Field(
        default=None,
        description="Full JSON audit report (populated when status=completed)",
    )
    pdf_available: bool = False
    error: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None


class HealthResponse(BaseModel):
    """Liveness/readiness check response."""

    status: Literal["ok", "degraded", "down"]
    version: str = "1.0.0"
    environment: str
    qdrant_connected: bool
    llm_provider: str
    embedding_provider: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DocumentIngestResponse(BaseModel):
    """Returned after ingesting a compliance document into Qdrant."""

    document_id: str
    collection: str
    chunks_ingested: int
    message: str


class CollectionInfoResponse(BaseModel):
    """Info about a single Qdrant collection."""

    name: str
    vector_count: int
    description: str


class CollectionsListResponse(BaseModel):
    """List of all Qdrant collections."""

    collections: list[CollectionInfoResponse]
    total_vectors: int
