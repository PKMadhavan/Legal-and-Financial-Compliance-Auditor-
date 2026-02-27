"""
Audit endpoints.

POST /api/v1/audit/run        → async (202, returns job_id for polling)
POST /api/v1/audit/run/sync   → synchronous (waits, returns full result)
GET  /api/v1/audit/{job_id}   → poll status
GET  /api/v1/audit/{job_id}/report.pdf → download PDF
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from auditor.api.models.requests import AuditJobRequest
from auditor.api.models.responses import AuditJobResponse, AuditResultResponse
from auditor.config import get_settings
from auditor.graph.state import AuditState
from auditor.parsers.factory import detect_mime_type

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/audit", tags=["audit"])


# ---- In-memory job store (replace with Redis for multi-worker prod) ----

_JOB_STORE: dict[str, dict[str, Any]] = {}


def _get_job(job_id: str) -> dict[str, Any] | None:
    return _JOB_STORE.get(job_id)


def _set_job(job_id: str, data: dict[str, Any]) -> None:
    _JOB_STORE[job_id] = data


# ---- Shared helpers ----

def _decode_and_save(request: AuditJobRequest, job_id: str) -> tuple[str, str]:
    """
    Decode base64 content, save to upload_dir/{job_id}/filename.
    Returns (file_path, mime_type).
    """
    settings = get_settings()
    upload_path = Path(settings.upload_dir) / job_id
    upload_path.mkdir(parents=True, exist_ok=True)

    file_path = str(upload_path / request.filename)
    raw_bytes = base64.b64decode(request.content_base64)

    if len(raw_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_size_mb}MB limit",
        )

    with open(file_path, "wb") as f:
        f.write(raw_bytes)

    mime_type = detect_mime_type(file_path, request.filename)
    return file_path, mime_type


def _build_initial_state(
    job_id: str,
    file_path: str,
    mime_type: str,
    request: AuditJobRequest,
) -> AuditState:
    settings = get_settings()
    return AuditState(
        job_id=job_id,
        user_id=request.user_id,
        document_path=file_path,
        document_mime_type=mime_type,
        document_raw_bytes=None,
        doc_type=None,
        chunks=[],
        retrieved_rules=[],
        findings=[],
        critic_feedback=[],
        current_confidence=0.0,
        iteration_count=0,
        max_iterations=settings.max_iterations,
        should_continue=False,
        audit_report_json=None,
        audit_report_pdf_bytes=None,
        final_status=None,
        errors=[],
        fatal_error=None,
    )


async def _run_graph(job_id: str, initial_state: AuditState) -> None:
    """Execute the LangGraph audit workflow (runs in background task)."""
    from auditor.graph.graph import build_graph

    _set_job(job_id, {**(_get_job(job_id) or {}), "status": "running"})
    start = time.monotonic()

    try:
        graph = build_graph()
        config = {"configurable": {"thread_id": job_id}}
        final_state = await graph.ainvoke(initial_state, config=config)

        duration = time.monotonic() - start
        _set_job(job_id, {
            "status": "completed",
            "result": final_state.get("audit_report_json"),
            "pdf_bytes": final_state.get("audit_report_pdf_bytes", b""),
            "completed_at": datetime.utcnow().isoformat(),
            "duration_seconds": round(duration, 2),
        })
        logger.info("audit_job_completed", job_id=job_id, duration=duration)

    except Exception as exc:
        duration = time.monotonic() - start
        logger.exception("audit_job_failed", job_id=job_id, error=str(exc))
        _set_job(job_id, {
            "status": "failed",
            "error": str(exc),
            "completed_at": datetime.utcnow().isoformat(),
            "duration_seconds": round(duration, 2),
        })


# ---- Endpoints ----

@router.post(
    "/run",
    response_model=AuditJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit async audit job",
    description=(
        "Accepts a document (base64-encoded), enqueues an audit job, "
        "and returns a job_id immediately. Poll GET /audit/{job_id} for results."
    ),
)
async def submit_audit_job(
    request: AuditJobRequest,
    background_tasks: BackgroundTasks,
) -> AuditJobResponse:
    job_id = str(uuid.uuid4())
    created_at = datetime.utcnow()

    structlog.contextvars.bind_contextvars(job_id=job_id)
    logger.info("audit_job_submitted", filename=request.filename)

    try:
        file_path, mime_type = _decode_and_save(request, job_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to process uploaded file: {exc}",
        ) from exc

    initial_state = _build_initial_state(job_id, file_path, mime_type, request)

    _set_job(job_id, {
        "status": "queued",
        "created_at": created_at.isoformat(),
        "filename": request.filename,
    })

    background_tasks.add_task(_run_graph, job_id, initial_state)

    return AuditJobResponse(job_id=job_id, status="queued", created_at=created_at)


@router.post(
    "/run/sync",
    response_model=AuditResultResponse,
    summary="Synchronous audit (waits for completion)",
    description=(
        "Runs the full audit and waits. Best for documents ≤5MB. "
        "Times out after 180 seconds."
    ),
)
async def submit_audit_job_sync(request: AuditJobRequest) -> AuditResultResponse:
    job_id = str(uuid.uuid4())
    created_at = datetime.utcnow()

    structlog.contextvars.bind_contextvars(job_id=job_id)
    logger.info("audit_sync_job_submitted", filename=request.filename)

    try:
        file_path, mime_type = _decode_and_save(request, job_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process file: {exc}") from exc

    initial_state = _build_initial_state(job_id, file_path, mime_type, request)
    _set_job(job_id, {"status": "running", "created_at": created_at.isoformat()})

    try:
        await asyncio.wait_for(_run_graph(job_id, initial_state), timeout=180.0)
    except asyncio.TimeoutError:
        _set_job(job_id, {"status": "failed", "error": "Audit timed out after 180 seconds"})
        raise HTTPException(status_code=408, detail="Audit job timed out")

    job = _get_job(job_id) or {}
    completed_at_str = job.get("completed_at")
    completed_at = datetime.fromisoformat(completed_at_str) if completed_at_str else None

    return AuditResultResponse(
        job_id=job_id,
        status=job.get("status", "failed"),
        result=job.get("result"),
        pdf_available=bool(job.get("pdf_bytes")),
        error=job.get("error"),
        created_at=created_at,
        completed_at=completed_at,
        duration_seconds=job.get("duration_seconds"),
    )


@router.get(
    "/{job_id}",
    response_model=AuditResultResponse,
    summary="Get audit job status and result",
)
async def get_audit_status(job_id: str) -> AuditResultResponse:
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    created_str = job.get("created_at")
    completed_str = job.get("completed_at")

    return AuditResultResponse(
        job_id=job_id,
        status=job.get("status", "unknown"),
        result=job.get("result"),
        pdf_available=bool(job.get("pdf_bytes")),
        error=job.get("error"),
        created_at=datetime.fromisoformat(created_str) if created_str else None,
        completed_at=datetime.fromisoformat(completed_str) if completed_str else None,
        duration_seconds=job.get("duration_seconds"),
    )


@router.get(
    "/{job_id}/report.pdf",
    summary="Download PDF audit report",
    response_description="PDF file stream",
)
async def download_pdf_report(job_id: str) -> StreamingResponse:
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    if job.get("status") != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is not yet complete (status: {job.get('status')})",
        )

    pdf_bytes: bytes = job.get("pdf_bytes", b"")
    if not pdf_bytes:
        raise HTTPException(status_code=404, detail="PDF report not available for this job")

    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="audit_{job_id}.pdf"',
            "Content-Length": str(len(pdf_bytes)),
        },
    )
