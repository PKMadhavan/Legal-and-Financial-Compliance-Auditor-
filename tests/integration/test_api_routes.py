"""
Integration tests for FastAPI routes using httpx AsyncClient.

These tests mock Qdrant and the LangGraph execution to verify the
API layer (request parsing, routing, response shapes) without
requiring live external services.
"""

from __future__ import annotations

import asyncio
import base64
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def async_client(test_app):
    """Provide an async HTTPX client wired to the FastAPI app."""
    async with AsyncClient(
        transport=ASGITransport(app=test_app), base_url="http://test"
    ) as client:
        yield client


class TestHealthRoutes:
    """Test /health and /ready endpoints."""

    @pytest.mark.asyncio
    async def test_health_returns_200(self, async_client: AsyncClient) -> None:
        response = await async_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "llm_provider" in data

    @pytest.mark.asyncio
    async def test_ready_returns_200_when_qdrant_ok(self, async_client: AsyncClient) -> None:
        with patch("auditor.api.routes.health.ping_qdrant", return_value=True), \
             patch("auditor.api.routes.health.get_qdrant_client", return_value=AsyncMock()):
            response = await async_client.get("/ready")
        assert response.status_code == 200
        assert response.json()["qdrant_connected"] is True

    @pytest.mark.asyncio
    async def test_ready_returns_503_when_qdrant_down(self, async_client: AsyncClient) -> None:
        with patch("auditor.api.routes.health.ping_qdrant", return_value=False), \
             patch("auditor.api.routes.health.get_qdrant_client", return_value=AsyncMock()):
            response = await async_client.get("/ready")
        assert response.status_code == 503
        assert response.json()["qdrant_connected"] is False


class TestAuditRoutes:
    """Test /api/v1/audit/* endpoints."""

    @pytest.mark.asyncio
    async def test_submit_job_returns_202(
        self, async_client: AsyncClient, sample_pdf_base64: str
    ) -> None:
        response = await async_client.post(
            "/api/v1/audit/run",
            json={
                "filename": "test_contract.pdf",
                "content_base64": sample_pdf_base64,
            },
        )
        assert response.status_code == 202
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "queued"

    @pytest.mark.asyncio
    async def test_submit_job_invalid_extension_returns_422(
        self, async_client: AsyncClient
    ) -> None:
        response = await async_client.post(
            "/api/v1/audit/run",
            json={
                "filename": "image.png",
                "content_base64": base64.b64encode(b"fake").decode(),
            },
        )
        assert response.status_code == 422  # Pydantic validation error

    @pytest.mark.asyncio
    async def test_get_job_not_found_returns_404(self, async_client: AsyncClient) -> None:
        response = await async_client.get("/api/v1/audit/nonexistent-job-id")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_pdf_download_not_found_returns_404(self, async_client: AsyncClient) -> None:
        response = await async_client.get("/api/v1/audit/nonexistent-job/report.pdf")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_submit_and_poll_job(
        self, async_client: AsyncClient, sample_pdf_base64: str
    ) -> None:
        """Submit a job, then poll for its status."""
        # Submit
        resp = await async_client.post(
            "/api/v1/audit/run",
            json={"filename": "test.pdf", "content_base64": sample_pdf_base64},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        # Poll (job may still be queued/running)
        poll_resp = await async_client.get(f"/api/v1/audit/{job_id}")
        assert poll_resp.status_code == 200
        assert poll_resp.json()["job_id"] == job_id
        assert poll_resp.json()["status"] in ("queued", "running", "completed", "failed")


class TestDocumentRoutes:
    """Test /api/v1/documents/* endpoints."""

    @pytest.mark.asyncio
    async def test_ingest_invalid_collection_returns_400(
        self, async_client: AsyncClient, sample_pdf_base64: str
    ) -> None:
        response = await async_client.post(
            "/api/v1/documents/ingest",
            json={
                "collection": "nonexistent_collection",
                "filename": "rules.pdf",
                "content_base64": sample_pdf_base64,
            },
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_list_collections_returns_200(self, async_client: AsyncClient) -> None:
        with patch("auditor.api.routes.documents.get_qdrant_client") as mock_client:
            mock_info = MagicMock()
            mock_info.vectors_count = 42
            mock_client.return_value.get_collection = AsyncMock(return_value=mock_info)
            response = await async_client.get("/api/v1/documents/collections")

        assert response.status_code == 200
        data = response.json()
        assert "collections" in data
        assert "total_vectors" in data
        assert len(data["collections"]) > 0
