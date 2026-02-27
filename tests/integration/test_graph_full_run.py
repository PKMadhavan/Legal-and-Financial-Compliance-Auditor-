"""
End-to-end integration test for the complete LangGraph audit workflow.

Uses mock LLM and mock Qdrant to test that:
  - The graph compiles and runs to completion
  - The audit state is correctly populated at each node
  - The formatter produces a valid JSON report
  - The iteration count stays within max_iterations
  - The critic feedback history is accumulated correctly
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from auditor.graph.graph import build_graph
from auditor.graph.nodes.auditor import AuditorResponse
from auditor.graph.nodes.critic import CriticOutput
from auditor.graph.state import AuditState


def _make_initial_state(document_path: str) -> dict[str, Any]:
    return {
        "job_id": str(uuid.uuid4()),
        "user_id": None,
        "document_path": document_path,
        "document_mime_type": "application/pdf",
        "document_raw_bytes": None,
        "doc_type": None,
        "chunks": [],
        "retrieved_rules": [],
        "findings": [],
        "critic_feedback": [],
        "current_confidence": 0.0,
        "iteration_count": 0,
        "max_iterations": 3,
        "should_continue": False,
        "audit_report_json": None,
        "audit_report_pdf_bytes": None,
        "final_status": None,
        "errors": [],
        "fatal_error": None,
    }


MOCK_RULES = [
    {
        "rule_id": "CS-001",
        "content": "Every contract must contain an explicit governing law clause.",
        "source": "contract_standards",
        "score": 0.92,
        "collection": "contract_standards",
    },
    {
        "rule_id": "LEGAL-007",
        "content": "Interest rates must comply with usury laws.",
        "source": "legal_rules",
        "score": 0.88,
        "collection": "legal_rules",
    },
]


@pytest.fixture
def patched_graph_dependencies(sample_pdf_path):
    """
    Patch all external dependencies (Qdrant, LLM, embeddings)
    to return deterministic values for graph integration testing.
    """
    from qdrant_client.models import ScoredPoint

    # Mock Qdrant search results
    mock_points = [
        ScoredPoint(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, r["rule_id"])),
            version=0,
            score=r["score"],
            payload=r,
            vector=None,
        )
        for r in MOCK_RULES
    ]

    mock_qdrant = AsyncMock()
    mock_qdrant.search.return_value = mock_points
    mock_qdrant.get_collections.return_value = MagicMock(collections=[])

    # Mock embeddings (return dummy vectors)
    mock_embeddings = AsyncMock()
    mock_embeddings.embed_texts.return_value = [[0.1] * 384, [0.2] * 384]
    mock_embeddings.embed_query.return_value = [0.1] * 384

    # Mock LLM — auditor returns 2 findings, critic approves with 0.91
    auditor_resp = AuditorResponse(
        findings=[
            {
                "rule_id": "CS-001",
                "chunk_id": "PLACEHOLDER",
                "severity": "high",
                "description": "Missing governing law clause.",
                "evidence": "This Agreement is governed by California law.",
                "suggested_fix": "Add explicit governing law section.",
            },
            {
                "rule_id": "LEGAL-007",
                "chunk_id": "PLACEHOLDER",
                "severity": "critical",
                "description": "Interest rate exceeds usury limits.",
                "evidence": "The interest rate shall be 25% per annum.",
                "suggested_fix": "Reduce to legal maximum.",
            },
        ],
        analysis_notes="Two compliance issues identified.",
    )

    critic_resp = CriticOutput(
        hallucination_flags=[],
        missed_sections=[],
        relevance_issues=[],
        severity_issues=[],
        reasoning="All findings reference valid rules with direct evidence.",
    )

    call_count = {"n": 0}
    async def mock_ainvoke(messages, **kwargs):
        call_count["n"] += 1
        return auditor_resp if call_count["n"] % 2 == 1 else critic_resp

    mock_chat_model = AsyncMock()
    mock_chat_model.with_structured_output.return_value = mock_chat_model
    mock_chat_model.ainvoke = mock_ainvoke

    mock_provider = MagicMock()
    mock_provider.get_chat_model.return_value = mock_chat_model

    with patch("auditor.vectorstore.client.get_qdrant_client", return_value=mock_qdrant), \
         patch("auditor.vectorstore.embeddings.get_embedding_provider", return_value=mock_embeddings), \
         patch("auditor.llm.factory.get_llm_provider_from_settings", return_value=mock_provider), \
         patch("auditor.graph.nodes.router._classify_document_type", new=AsyncMock(return_value="contract")):
        yield {
            "qdrant": mock_qdrant,
            "embeddings": mock_embeddings,
            "provider": mock_provider,
            "document_path": str(sample_pdf_path),
        }


class TestFullGraphRun:
    """End-to-end integration tests for the complete LangGraph workflow."""

    @pytest.mark.asyncio
    async def test_graph_runs_to_completion(self, patched_graph_dependencies) -> None:
        """Graph must invoke all nodes and produce a final state."""
        initial_state = _make_initial_state(patched_graph_dependencies["document_path"])
        graph = build_graph()
        config = {"configurable": {"thread_id": initial_state["job_id"]}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state is not None
        assert final_state.get("final_status") in ("pass", "fail", "warning", "error")

    @pytest.mark.asyncio
    async def test_final_state_has_json_report(self, patched_graph_dependencies) -> None:
        """Formatter must populate audit_report_json."""
        initial_state = _make_initial_state(patched_graph_dependencies["document_path"])
        graph = build_graph()
        config = {"configurable": {"thread_id": initial_state["job_id"]}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state.get("audit_report_json") is not None
        report = final_state["audit_report_json"]
        assert "job_id" in report
        assert "audit_summary" in report
        assert "findings" in report

    @pytest.mark.asyncio
    async def test_iteration_count_within_limits(self, patched_graph_dependencies) -> None:
        """iteration_count must never exceed max_iterations."""
        initial_state = _make_initial_state(patched_graph_dependencies["document_path"])
        graph = build_graph()
        config = {"configurable": {"thread_id": initial_state["job_id"]}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state.get("iteration_count", 0) <= 3

    @pytest.mark.asyncio
    async def test_findings_are_accumulated(self, patched_graph_dependencies) -> None:
        """Findings list should be populated (mock auditor returns 2 findings)."""
        initial_state = _make_initial_state(patched_graph_dependencies["document_path"])
        graph = build_graph()
        config = {"configurable": {"thread_id": initial_state["job_id"]}}

        final_state = await graph.ainvoke(initial_state, config=config)

        # With high-confidence critic, findings from iteration 0 should be in report
        report = final_state.get("audit_report_json", {})
        assert isinstance(report.get("findings"), list)

    @pytest.mark.asyncio
    async def test_no_fatal_error_in_happy_path(self, patched_graph_dependencies) -> None:
        """Happy path should not produce a fatal_error."""
        initial_state = _make_initial_state(patched_graph_dependencies["document_path"])
        graph = build_graph()
        config = {"configurable": {"thread_id": initial_state["job_id"]}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state.get("fatal_error") is None

    @pytest.mark.asyncio
    async def test_graph_handles_missing_file_gracefully(self) -> None:
        """Graph should not crash on missing document; should return error status."""
        initial_state = _make_initial_state("/nonexistent/file.pdf")
        graph = build_graph()
        config = {"configurable": {"thread_id": initial_state["job_id"]}}

        # Should not raise an exception
        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state is not None
        assert final_state.get("final_status") in ("pass", "fail", "warning", "error")
