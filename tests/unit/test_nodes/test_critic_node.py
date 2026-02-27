"""
Unit tests for the Critic node — the self-correction engine.

Tests:
  - Confidence score computation (deterministic deduction logic)
  - should_loop_or_finish conditional edge routing
  - Critic correctly flags hallucinations (rule_ids not in retrieved set)
  - Hard stop at max_iterations
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from auditor.graph.graph import should_loop_or_finish
from auditor.graph.nodes.critic import _compute_confidence_score, _is_critical_chunk, CriticOutput
from auditor.graph.state import AuditState, Finding


def make_finding(rule_id: str = "CS-001", chunk_id: str = "chunk-1", iteration: int = 0) -> Finding:
    return Finding(
        finding_id=str(uuid.uuid4()),
        chunk_id=chunk_id,
        rule_id=rule_id,
        severity="high",
        description="Test finding",
        evidence="Test evidence text",
        suggested_fix="Test fix",
        iteration=iteration,
    )


def make_chunk(chunk_id: str = "chunk-1", content: str = "Standard clause text") -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": "job-001",
        "content": content,
        "metadata": {},
    }


class TestConfidenceScoreComputation:
    """Test the deterministic confidence score deduction model."""

    def test_perfect_audit_scores_1_0(self) -> None:
        critic_output = CriticOutput(
            hallucination_flags=[],
            missed_sections=[],
            relevance_issues=[],
            severity_issues=[],
            reasoning="All findings are accurate",
        )
        chunks = [make_chunk()]
        score = _compute_confidence_score(critic_output, chunks)
        assert score == 1.0

    def test_one_hallucination_deducts_0_15(self) -> None:
        critic_output = CriticOutput(
            hallucination_flags=["finding-fake"],
            missed_sections=[],
            relevance_issues=[],
            severity_issues=[],
            reasoning="One hallucination found",
        )
        score = _compute_confidence_score(critic_output, [])
        assert score == pytest.approx(0.85, abs=0.001)

    def test_two_hallucinations_deduct_0_30(self) -> None:
        critic_output = CriticOutput(
            hallucination_flags=["f1", "f2"],
            missed_sections=[],
            relevance_issues=[],
            severity_issues=[],
            reasoning="Two hallucinations",
        )
        score = _compute_confidence_score(critic_output, [])
        assert score == pytest.approx(0.70, abs=0.001)

    def test_critical_missed_section_deducts_0_10(self) -> None:
        chunk_id = "chunk-critical"
        chunks = [make_chunk(chunk_id=chunk_id, content="The interest rate is 15% and $50,000 payment due.")]
        critic_output = CriticOutput(
            hallucination_flags=[],
            missed_sections=[chunk_id],
            relevance_issues=[],
            severity_issues=[],
            reasoning="Missed critical section",
        )
        score = _compute_confidence_score(critic_output, chunks)
        assert score == pytest.approx(0.90, abs=0.001)

    def test_non_critical_missed_section_deducts_0_05(self) -> None:
        chunk_id = "chunk-minor"
        chunks = [make_chunk(chunk_id=chunk_id, content="General boilerplate definitions section.")]
        critic_output = CriticOutput(
            hallucination_flags=[],
            missed_sections=[chunk_id],
            relevance_issues=[],
            severity_issues=[],
            reasoning="Missed minor section",
        )
        score = _compute_confidence_score(critic_output, chunks)
        assert score == pytest.approx(0.95, abs=0.001)

    def test_combined_issues_floor_at_zero(self) -> None:
        """Score cannot go below 0.0 even with many issues."""
        critic_output = CriticOutput(
            hallucination_flags=["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"],
            missed_sections=[],
            relevance_issues=["f1", "f2"],
            severity_issues=["f1"],
            reasoning="Many issues",
        )
        score = _compute_confidence_score(critic_output, [])
        assert score == 0.0

    def test_relevance_issue_deducts_0_05(self) -> None:
        critic_output = CriticOutput(
            hallucination_flags=[],
            missed_sections=[],
            relevance_issues=["finding-irrelevant"],
            severity_issues=[],
            reasoning="One relevance issue",
        )
        score = _compute_confidence_score(critic_output, [])
        assert score == pytest.approx(0.95, abs=0.001)


class TestCriticalChunkDetection:
    """Test _is_critical_chunk for financial/legal content detection."""

    def test_dollar_amount_is_critical(self) -> None:
        assert _is_critical_chunk("Payment of $10,000 is due on signing.")

    def test_percentage_is_critical(self) -> None:
        assert _is_critical_chunk("Interest rate of 15% per annum applies.")

    def test_date_is_critical(self) -> None:
        assert _is_critical_chunk("Agreement expires on 12/31/2025.")

    def test_termination_is_critical(self) -> None:
        assert _is_critical_chunk("Either party may trigger termination.")

    def test_signature_is_critical(self) -> None:
        assert _is_critical_chunk("Signature of the authorized officer required.")

    def test_general_boilerplate_not_critical(self) -> None:
        assert not _is_critical_chunk("This section defines general terms and definitions.")


class TestConditionalEdge:
    """Test the should_loop_or_finish conditional edge function."""

    def _state(self, confidence: float, iteration: int, max_iter: int = 3) -> dict:
        return {
            "current_confidence": confidence,
            "iteration_count": iteration,
            "max_iterations": max_iter,
            "fatal_error": None,
        }

    def test_low_confidence_loops_to_auditor(self) -> None:
        state = self._state(confidence=0.72, iteration=1)
        assert should_loop_or_finish(state) == "auditor"

    def test_high_confidence_routes_to_formatter(self) -> None:
        state = self._state(confidence=0.91, iteration=1)
        assert should_loop_or_finish(state) == "formatter"

    def test_exactly_0_85_routes_to_formatter(self) -> None:
        state = self._state(confidence=0.85, iteration=1)
        assert should_loop_or_finish(state) == "formatter"

    def test_max_iterations_hard_stop(self) -> None:
        """Even with low confidence, stop at max_iterations."""
        state = self._state(confidence=0.50, iteration=3, max_iter=3)
        assert should_loop_or_finish(state) == "formatter"

    def test_fatal_error_routes_to_formatter(self) -> None:
        state = {
            "current_confidence": 0.50,
            "iteration_count": 1,
            "max_iterations": 3,
            "fatal_error": "Qdrant connection refused",
        }
        assert should_loop_or_finish(state) == "formatter"

    def test_first_iteration_low_confidence_loops(self) -> None:
        state = self._state(confidence=0.60, iteration=1)
        assert should_loop_or_finish(state) == "auditor"

    def test_second_iteration_still_loops_if_low(self) -> None:
        state = self._state(confidence=0.75, iteration=2)
        assert should_loop_or_finish(state) == "auditor"

    def test_third_iteration_always_stops(self) -> None:
        state = self._state(confidence=0.40, iteration=3)
        assert should_loop_or_finish(state) == "formatter"
