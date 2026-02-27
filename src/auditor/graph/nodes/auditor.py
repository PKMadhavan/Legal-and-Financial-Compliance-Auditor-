"""
Node C: Auditor Agent

The core AI agent that compares document chunks against compliance rules
and produces structured findings.

Key behaviours:
  - Uses LangChain .with_structured_output() → guaranteed JSON (no manual parsing).
  - On loop iterations (iteration_count > 0) it receives CriticFeedback and is
    instructed to re-examine missed sections and remove hallucinated findings.
  - Temperature=0 for deterministic, reproducible outputs.
  - Wrapped in tenacity retry with exponential back-off for transient LLM errors.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from auditor.graph.state import AuditState, CriticFeedback, Finding

logger = structlog.get_logger(__name__)


# ---- Pydantic models for structured LLM output ----

class FindingOutput(BaseModel):
    """A single compliance finding produced by the auditor LLM."""

    rule_id: str = Field(description="Exact rule_id from the provided rules list")
    chunk_id: str = Field(description="Exact chunk_id from the provided chunks list")
    severity: str = Field(description="One of: critical, high, medium, low, info")
    description: str = Field(description="Clear explanation of the compliance issue")
    evidence: str = Field(description="Verbatim quoted text from the document chunk")
    suggested_fix: str = Field(description="Concrete, actionable remediation recommendation")


class AuditorResponse(BaseModel):
    """Complete structured response from the auditor LLM."""

    findings: list[FindingOutput] = Field(
        default_factory=list,
        description="List of compliance findings. Empty list if document is fully compliant.",
    )
    analysis_notes: str = Field(
        default="",
        description="Brief notes on the overall audit approach for this iteration.",
    )


# ---- System prompts ----

_SYSTEM_PROMPT_BASE = """You are a senior legal and financial compliance auditor with 20 years of experience.

Your task is to compare document chunks against the provided compliance rules and identify ALL discrepancies.

STRICT RULES:
1. You MUST only reference rule_ids that are explicitly listed in the provided rules.
2. Never invent, extrapolate, or paraphrase rule IDs — use them verbatim.
3. For every finding, quote the EXACT text from the document as evidence.
4. Assign severity objectively:
   - critical: violation that creates immediate legal liability or financial fraud risk
   - high: material non-compliance that must be remediated before execution
   - medium: notable issue that should be addressed
   - low: minor deviation from best practice
   - info: observation with no compliance impact
5. If a section is fully compliant, do NOT create a finding for it.
6. Cover ALL chunks — do not skip any section of the document."""

_FEEDBACK_ADDENDUM = """
IMPORTANT — ITERATION {iteration} CORRECTIONS:
The quality control critic found the following issues with your previous audit:

Hallucinated findings (rule_ids you invented — DO NOT repeat these):
{hallucination_flags}

Missed sections (chunk_ids you failed to address — YOU MUST cover these):
{missed_sections}

Low-relevance findings (findings where the rule does not actually apply):
{relevance_issues}

Critic reasoning: {reasoning}

Please re-audit with these corrections. Produce a clean, complete finding list."""


def _build_system_prompt(iteration: int, latest_feedback: Optional[CriticFeedback]) -> str:
    if iteration == 0 or latest_feedback is None:
        return _SYSTEM_PROMPT_BASE

    return _SYSTEM_PROMPT_BASE + _FEEDBACK_ADDENDUM.format(
        iteration=iteration,
        hallucination_flags="\n".join(latest_feedback["hallucination_flags"]) or "None",
        missed_sections="\n".join(latest_feedback["missed_sections"]) or "None",
        relevance_issues="\n".join(latest_feedback["relevance_issues"]) or "None",
        reasoning=latest_feedback["reasoning"],
    )


def _build_human_message(
    chunks: list[dict[str, Any]],
    rules: list[dict[str, Any]],
) -> str:
    """Format chunks and rules into the human message."""
    chunks_text = "\n\n".join(
        f"[CHUNK {c['chunk_id']}]\n{c['content']}" for c in chunks
    )
    rules_text = "\n\n".join(
        f"[RULE {r['rule_id']}] (source: {r['source']}, score: {r['score']:.2f})\n{r['content']}"
        for r in rules
    )
    return (
        f"=== DOCUMENT CHUNKS ===\n{chunks_text}\n\n"
        f"=== COMPLIANCE RULES ===\n{rules_text}\n\n"
        "Analyse every chunk against the rules above and produce your structured findings."
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=16),
    reraise=True,
)
async def _call_auditor_llm(
    system_prompt: str,
    human_message: str,
) -> AuditorResponse:
    """Call the LLM with structured output, retrying on transient errors."""
    from auditor.llm.factory import get_llm_provider_from_settings

    provider = get_llm_provider_from_settings()
    llm = provider.get_chat_model()
    structured_llm = llm.with_structured_output(AuditorResponse)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_message),
    ]
    result = await structured_llm.ainvoke(messages)
    return result  # type: ignore[return-value]


async def auditor_node(state: AuditState) -> dict[str, Any]:
    """
    Node C: Audit document chunks against compliance rules.

    Consumes: chunks, retrieved_rules, critic_feedback, iteration_count
    Produces: findings (accumulates), iteration_count (incremented)
    """
    job_id = state["job_id"]
    iteration = state.get("iteration_count", 0)
    structlog.contextvars.bind_contextvars(job_id=job_id, node="auditor", iteration=iteration)
    logger.info("auditor_node_start", chunks=len(state["chunks"]), rules=len(state["retrieved_rules"]))

    errors: list[str] = []
    findings: list[Finding] = []

    try:
        if not state["chunks"]:
            errors.append("Auditor received no document chunks — skipping audit")
            return {"findings": [], "iteration_count": iteration + 1, "errors": errors}

        if not state["retrieved_rules"]:
            errors.append("Auditor received no compliance rules — Qdrant may be empty. Run seed script.")
            return {"findings": [], "iteration_count": iteration + 1, "errors": errors}

        # Get the most recent critic feedback (if any)
        latest_feedback: Optional[CriticFeedback] = (
            state["critic_feedback"][-1] if state.get("critic_feedback") else None
        )

        system_prompt = _build_system_prompt(iteration, latest_feedback)
        human_message = _build_human_message(
            chunks=state["chunks"],
            rules=state["retrieved_rules"],
        )

        auditor_response: AuditorResponse = await _call_auditor_llm(system_prompt, human_message)

        # Map LLM output → Finding TypedDicts
        valid_rule_ids = {r["rule_id"] for r in state["retrieved_rules"]}
        valid_chunk_ids = {c["chunk_id"] for c in state["chunks"]}

        for raw_finding in auditor_response.findings:
            # Pre-filter obvious hallucinations (rule_id not in retrieved set)
            if raw_finding.rule_id not in valid_rule_ids:
                logger.warning(
                    "auditor_hallucination_prefilterd",
                    rule_id=raw_finding.rule_id,
                    iteration=iteration,
                )
                errors.append(
                    f"Auditor referenced non-existent rule_id '{raw_finding.rule_id}' — pre-filtered"
                )
                continue

            chunk_id = raw_finding.chunk_id if raw_finding.chunk_id in valid_chunk_ids else "unknown"

            severity = raw_finding.severity.lower()
            if severity not in {"critical", "high", "medium", "low", "info"}:
                severity = "medium"

            findings.append(
                Finding(
                    finding_id=str(uuid.uuid4()),
                    chunk_id=chunk_id,
                    rule_id=raw_finding.rule_id,
                    severity=severity,  # type: ignore[arg-type]
                    description=raw_finding.description,
                    evidence=raw_finding.evidence,
                    suggested_fix=raw_finding.suggested_fix,
                    iteration=iteration,
                )
            )

        logger.info(
            "auditor_node_complete",
            findings_produced=len(findings),
            iteration=iteration,
        )

    except Exception as exc:
        logger.exception("auditor_node_error", error=str(exc))
        errors.append(f"Auditor node failed on iteration {iteration}: {exc}")

    return {
        "findings": findings,
        "iteration_count": iteration + 1,
        "errors": errors,
    }
