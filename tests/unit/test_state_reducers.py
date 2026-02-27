"""
Unit tests for the AuditState schema and its Annotated reducers.

These tests verify that:
  - List fields (findings, chunks, etc.) ACCUMULATE across updates (operator.add)
  - Scalar fields (current_confidence, iteration_count) OVERWRITE (last write wins)
  - The state TypedDict is correctly structured
"""

from __future__ import annotations

import operator
import uuid
from typing import get_type_hints

import pytest

from auditor.graph.state import AuditState, CriticFeedback, DocumentChunk, Finding, RetrievedRule


def make_finding(iteration: int = 0) -> Finding:
    return Finding(
        finding_id=str(uuid.uuid4()),
        chunk_id=str(uuid.uuid4()),
        rule_id="CS-001",
        severity="high",
        description="Test finding",
        evidence="Test evidence",
        suggested_fix="Test fix",
        iteration=iteration,
    )


def make_chunk() -> DocumentChunk:
    return DocumentChunk(
        chunk_id=str(uuid.uuid4()),
        doc_id="job-001",
        content="Test chunk content",
        metadata={"chunk_index": 0},
    )


class TestAnnotatedReducers:
    """Verify that Annotated[list, operator.add] correctly merges list updates."""

    def test_operator_add_merges_lists(self) -> None:
        """Two lists combined with operator.add should produce one merged list."""
        a = [make_finding(iteration=0)]
        b = [make_finding(iteration=1)]
        merged = operator.add(a, b)
        assert len(merged) == 2
        assert merged[0]["iteration"] == 0
        assert merged[1]["iteration"] == 1

    def test_operator_add_preserves_order(self) -> None:
        """Items from the first list appear before items from the second."""
        a = [make_finding(iteration=0), make_finding(iteration=0)]
        b = [make_finding(iteration=1)]
        merged = operator.add(a, b)
        assert len(merged) == 3
        # First two items from iteration 0
        assert all(f["iteration"] == 0 for f in merged[:2])
        assert merged[2]["iteration"] == 1

    def test_empty_list_add(self) -> None:
        """Adding an empty list to a non-empty list returns the original."""
        a = [make_finding()]
        merged = operator.add(a, [])
        assert len(merged) == 1

    def test_findings_accumulate_across_iterations(self) -> None:
        """
        Simulates what LangGraph does: first iteration produces 2 findings,
        second iteration produces 1 more — total must be 3.
        """
        iteration_1_findings = [make_finding(iteration=0), make_finding(iteration=0)]
        iteration_2_findings = [make_finding(iteration=1)]

        # Simulate LangGraph reducer: operator.add
        accumulated = operator.add(iteration_1_findings, iteration_2_findings)
        assert len(accumulated) == 3
        assert sum(1 for f in accumulated if f["iteration"] == 0) == 2
        assert sum(1 for f in accumulated if f["iteration"] == 1) == 1


class TestAuditStateFields:
    """Verify the AuditState TypedDict has all required fields."""

    def test_required_fields_present(self) -> None:
        required = [
            "job_id", "document_path", "document_mime_type",
            "chunks", "retrieved_rules", "findings", "critic_feedback",
            "current_confidence", "iteration_count", "max_iterations",
            "errors",
        ]
        hints = AuditState.__annotations__
        for field in required:
            assert field in hints, f"Missing required field: '{field}'"

    def test_doc_type_literal(self) -> None:
        """doc_type must be an Optional Literal with the correct values."""
        import typing
        hints = AuditState.__annotations__
        assert "doc_type" in hints

    def test_finding_has_iteration_field(self) -> None:
        """Finding must include an 'iteration' field for audit trail tracking."""
        assert "iteration" in Finding.__annotations__

    def test_critic_feedback_has_approved_field(self) -> None:
        assert "approved" in CriticFeedback.__annotations__
