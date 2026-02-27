"""
Unit tests for Node A: Router/Parser.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from auditor.graph.nodes.router import router_node


class TestRouterNode:
    """Test router_node parsing and chunking behaviour."""

    @pytest.mark.asyncio
    async def test_router_produces_chunks(self, sample_pdf_path) -> None:
        """Router should produce at least one chunk from a valid PDF."""
        state = {
            "job_id": str(uuid.uuid4()),
            "document_path": str(sample_pdf_path),
            "document_mime_type": "application/pdf",
            "chunks": [],
            "errors": [],
        }

        # Mock LLM classification to return "contract"
        with patch("auditor.graph.nodes.router._classify_document_type", new=AsyncMock(return_value="contract")):
            result = await router_node(state)  # type: ignore

        assert result["doc_type"] == "contract"
        assert len(result["chunks"]) > 0
        assert result["document_raw_bytes"] is None  # cleared after parsing

    @pytest.mark.asyncio
    async def test_router_clears_raw_bytes(self, sample_pdf_path) -> None:
        """Router must set document_raw_bytes to None to free memory."""
        state = {
            "job_id": str(uuid.uuid4()),
            "document_path": str(sample_pdf_path),
            "document_mime_type": "application/pdf",
            "chunks": [],
            "errors": [],
        }
        with patch("auditor.graph.nodes.router._classify_document_type", new=AsyncMock(return_value="unknown")):
            result = await router_node(state)  # type: ignore
        assert result["document_raw_bytes"] is None

    @pytest.mark.asyncio
    async def test_router_handles_missing_file(self) -> None:
        """Router should return empty chunks and append to errors on missing file."""
        state = {
            "job_id": str(uuid.uuid4()),
            "document_path": "/nonexistent/file.pdf",
            "document_mime_type": "application/pdf",
            "chunks": [],
            "errors": [],
        }
        result = await router_node(state)  # type: ignore
        assert result["chunks"] == []
        assert len(result["errors"]) > 0

    @pytest.mark.asyncio
    async def test_router_chunk_structure(self, sample_pdf_path) -> None:
        """Each chunk must have chunk_id, doc_id, content, metadata."""
        state = {
            "job_id": "test-job-001",
            "document_path": str(sample_pdf_path),
            "document_mime_type": "application/pdf",
            "chunks": [],
            "errors": [],
        }
        with patch("auditor.graph.nodes.router._classify_document_type", new=AsyncMock(return_value="contract")):
            result = await router_node(state)  # type: ignore

        for chunk in result["chunks"]:
            assert "chunk_id" in chunk
            assert "doc_id" in chunk
            assert "content" in chunk
            assert "metadata" in chunk
            assert chunk["doc_id"] == "test-job-001"
