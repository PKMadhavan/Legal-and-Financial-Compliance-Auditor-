"""
Node D: Critic Agent — The Self-Correction Engine

This is the most technically significant node. It:
  1. Detects hallucinations: findings that cite rule_ids not in retrieved_rules.
  2. Detects missed sections: chunk_ids with no finding associated.
  3. Detects low-relevance findings: where rule content is semantically unrelated.
  4. Detects severity miscalibration: findings with wrong severity level.
  5. Computes a confidence score (0.0–1.0) with deterministic deduction logic.
  6. If score < threshold → sets should_continue=True (loop back to auditor).
  7. If score >= threshold → sets should_continue=False (proceed to formatter).

Confidence deduction model (additive penalties):
  -0.15 per confirmed hallucination
  -0.10 per missed critical section (chunk containing $, %, dates, signatures)
  -0.05 per missed non-critical section
  -0.05 per low-relevance finding
  -0.03 per severity miscalibration
  Floor: 0.0
"""

from __future__ import annotations

import re
from typing import Any, Optional

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from auditor.config import get_settings
from auditor.graph.state import AuditState, CriticFeedback, Finding, RetrievedRule

logger = structlog.get_logger(__name__)

# Patterns that indicate a "critical" section (financial data, dates, signatures)
_CRITICAL_SECTION_PATTERNS = [
    r"\$[\d,]+",           # dollar amounts
    r"\d+\s*%",            # percentages
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",  # dates
    r"\bsignature\b",
    r"\bindemnif",
    r"\bliabilit",
    r"\bwarrant",
    r"\btermination\b",
    r"\bgoverning law\b",
]


def _is_critical_chunk(content: str) -> bool:
    """Return True if a chunk contains financially/legally critical content."""
    lower = content.lower()
    return any(re.search(p, lower) for p in _CRITICAL_SECTION_PATTERNS)


# ---- Pydantic model for structured LLM output ----

class CriticOutput(BaseModel):
    """Structured response from the critic LLM."""

    hallucination_flags: list[str] = Field(
        default_factory=list,
        description="finding_ids where the cited rule_id was NOT in the provided rules list",
    )
    missed_sections: list[str] = Field(
        default_factory=list,
        description="chunk_ids that have no associated finding but should have been reviewed",
    )
    relevance_issues: list[str] = Field(
        default_factory=list,
        description="finding_ids where the cited rule does not actually apply to the chunk",
    )
    severity_issues: list[str] = Field(
        default_factory=list,
        description="finding_ids where the severity level appears miscalibrated",
    )
    reasoning: str = Field(
        description="Chain-of-thought explanation of the quality assessment"
    )


_SYSTEM_PROMPT = """You are a quality control critic for a legal compliance auditor AI system.

Your role is to rigorously evaluate the auditor's findings and identify these specific failure modes:

1. HALLUCINATIONS: Findings that cite a rule_id NOT present in the provided rules list.
   → Add the finding_id to hallucination_flags.

2. MISSED SECTIONS: Document chunks that have NO finding associated with them but contain
   content that should have been reviewed (legal clauses, financial figures, dates).
   → Add the chunk_id to missed_sections.

3. LOW RELEVANCE: Findings where the cited rule's content is semantically unrelated to
   the document chunk content (the auditor forced a connection that doesn't exist).
   → Add the finding_id to relevance_issues.

4. SEVERITY MISCALIBRATION: Findings where the severity level is clearly wrong
   (e.g. a missing signature block marked as "info" instead of "critical").
   → Add the finding_id to severity_issues.

Be precise and conservative — only flag genuine issues. False positives reduce audit quality."""


def _build_human_message(
    chunks: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> str:
    chunks_summary = "\n".join(
        f"chunk_id={c['chunk_id']} | preview={c['content'][:120].replace(chr(10),' ')}"
        for c in chunks
    )
    rules_summary = "\n".join(
        f"rule_id={r['rule_id']} | source={r['source']}"
        for r in rules
    )
    findings_summary = "\n".join(
        f"finding_id={f['finding_id']} | rule_id={f['rule_id']} | chunk_id={f['chunk_id']} "
        f"| severity={f['severity']} | desc={f['description'][:100]}"
        for f in findings
    )

    return (
        f"=== DOCUMENT CHUNKS ({len(chunks)} total) ===\n{chunks_summary}\n\n"
        f"=== RETRIEVED RULES ({len(rules)} total) ===\n{rules_summary}\n\n"
        f"=== AUDITOR FINDINGS ({len(findings)} total) ===\n"
        f"{findings_summary if findings else 'No findings produced.'}\n\n"
        "Evaluate the findings and identify any of the four failure modes described."
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=16),
    reraise=True,
)
async def _call_critic_llm(
    chunks: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> CriticOutput:
    """Call the critic LLM with structured output."""
    from auditor.llm.factory import get_llm_provider_from_settings

    provider = get_llm_provider_from_settings()
    llm = provider.get_chat_model()
    structured_llm = llm.with_structured_output(CriticOutput)

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=_build_human_message(chunks, rules, findings)),
    ]
    result = await structured_llm.ainvoke(messages)
    return result  # type: ignore[return-value]


def _compute_confidence_score(
    critic_output: CriticOutput,
    chunks: list[dict[str, Any]],
) -> float:
    """
    Compute a deterministic confidence score based on critic findings.

    Starts at 1.0 and applies penalty deductions.
    """
    score = 1.0

    # Hallucinations are the most serious issue
    score -= len(critic_output.hallucination_flags) * 0.15

    # Missed sections: heavier penalty for critical ones
    for chunk_id in critic_output.missed_sections:
        chunk_content = next(
            (c["content"] for c in chunks if c["chunk_id"] == chunk_id), ""
        )
        if _is_critical_chunk(chunk_content):
            score -= 0.10
        else:
            score -= 0.05

    # Relevance and severity issues
    score -= len(critic_output.relevance_issues) * 0.05
    score -= len(critic_output.severity_issues) * 0.03

    return max(0.0, round(score, 4))


async def critic_node(state: AuditState) -> dict[str, Any]:
    """
    Node D: Evaluate auditor findings and decide whether to loop.

    Consumes: findings, chunks, retrieved_rules, iteration_count
    Produces: critic_feedback (accumulates), current_confidence, should_continue
    """
    job_id = state["job_id"]
    iteration = state.get("iteration_count", 1) - 1  # critic runs after auditor increments
    structlog.contextvars.bind_contextvars(job_id=job_id, node="critic", iteration=iteration)
    logger.info("critic_node_start", findings_count=len(state["findings"]))

    settings = get_settings()
    errors: list[str] = []

    try:
        # Only evaluate findings from the current iteration
        current_findings = [f for f in state["findings"] if f.get("iteration") == iteration]

        critic_output: CriticOutput = await _call_critic_llm(
            chunks=state["chunks"],  # type: ignore[arg-type]
            rules=state["retrieved_rules"],  # type: ignore[arg-type]
            findings=current_findings,  # type: ignore[arg-type]
        )

        confidence = _compute_confidence_score(critic_output, state["chunks"])  # type: ignore[arg-type]
        approved = confidence >= settings.confidence_threshold

        feedback = CriticFeedback(
            iteration=iteration,
            confidence_score=confidence,
            hallucination_flags=critic_output.hallucination_flags,
            missed_sections=critic_output.missed_sections,
            relevance_issues=critic_output.relevance_issues,
            severity_issues=critic_output.severity_issues,
            reasoning=critic_output.reasoning,
            approved=approved,
        )

        logger.info(
            "critic_node_complete",
            confidence=confidence,
            approved=approved,
            hallucinations=len(critic_output.hallucination_flags),
            missed=len(critic_output.missed_sections),
            iteration=iteration,
        )

        return {
            "critic_feedback": [feedback],
            "current_confidence": confidence,
            "should_continue": not approved,
            "errors": errors,
        }

    except Exception as exc:
        logger.exception("critic_node_error", error=str(exc))
        # On critic failure: assume low confidence to trigger a retry
        # but cap at max_iterations via the conditional edge
        fallback_feedback = CriticFeedback(
            iteration=iteration,
            confidence_score=0.0,
            hallucination_flags=[],
            missed_sections=[],
            relevance_issues=[],
            severity_issues=[],
            reasoning=f"Critic failed with error: {exc}",
            approved=False,
        )
        return {
            "critic_feedback": [fallback_feedback],
            "current_confidence": 0.0,
            "should_continue": True,
            "errors": [f"Critic node failed: {exc}"],
        }
