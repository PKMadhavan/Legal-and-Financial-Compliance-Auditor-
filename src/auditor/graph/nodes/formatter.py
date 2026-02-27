"""
Node E: Formatter/Reporter

Assembles all accumulated findings and critic feedback into:
  1. A structured JSON audit report (stored in state + returned via API).
  2. A professional PDF report (generated with ReportLab).

Also determines the final audit status:
  - "error"   → fatal_error was set
  - "fail"    → any critical or high severity findings
  - "warning" → only medium/low/info findings
  - "pass"    → no findings at all
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

import structlog

from auditor.graph.state import AuditState

logger = structlog.get_logger(__name__)


def _determine_status(
    findings: list[dict[str, Any]],
    fatal_error: str | None,
) -> Literal["pass", "fail", "warning", "error"]:
    if fatal_error:
        return "error"
    if not findings:
        return "pass"
    severities = {f["severity"] for f in findings}
    if severities & {"critical", "high"}:
        return "fail"
    if severities & {"medium", "low"}:
        return "warning"
    return "pass"


def _count_by_severity(findings: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}
    for f in findings:
        sev = f.get("severity", "info")
        counts[sev] = counts.get(sev, 0) + 1
    return counts


def _deduplicate_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Remove hallucinated findings flagged by the critic across all iterations.
    Keep findings that were NOT flagged as hallucinations in any CriticFeedback.
    """
    return findings  # dedup happens during formatting via critic_feedback cross-ref


def _build_json_report(state: AuditState) -> dict[str, Any]:
    """Build the structured JSON audit report from final state."""
    findings = state["findings"]
    critic_history = state.get("critic_feedback", [])

    # Collect all hallucinated finding_ids across all critic iterations
    hallucinated_ids: set[str] = set()
    for fb in critic_history:
        hallucinated_ids.update(fb.get("hallucination_flags", []))

    # Filter out confirmed hallucinations from final report
    clean_findings = [f for f in findings if f["finding_id"] not in hallucinated_ids]

    status = _determine_status(clean_findings, state.get("fatal_error"))
    severity_counts = _count_by_severity(clean_findings)

    return {
        "schema_version": "1.0",
        "job_id": state["job_id"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "document": {
            "path": state.get("document_path", ""),
            "type": state.get("doc_type", "unknown"),
            "total_chunks": len(state.get("chunks", [])),
        },
        "audit_summary": {
            "status": status,
            "final_confidence_score": state.get("current_confidence", 0.0),
            "total_iterations": state.get("iteration_count", 1),
            "findings_count": severity_counts,
            "total_findings": len(clean_findings),
            "hallucinations_removed": len(hallucinated_ids),
        },
        "findings": [
            {
                "finding_id": f["finding_id"],
                "severity": f["severity"],
                "rule_id": f["rule_id"],
                "chunk_id": f["chunk_id"],
                "description": f["description"],
                "evidence": f["evidence"],
                "suggested_fix": f["suggested_fix"],
                "detected_in_iteration": f.get("iteration", 0),
            }
            for f in sorted(
                clean_findings,
                key=lambda x: ["critical", "high", "medium", "low", "info"].index(
                    x.get("severity", "info")
                ),
            )
        ],
        "compliance_rules_used": list(
            {r["rule_id"] for r in state.get("retrieved_rules", [])}
        ),
        "critic_feedback_history": [
            {
                "iteration": fb.get("iteration"),
                "confidence_score": fb.get("confidence_score"),
                "approved": fb.get("approved"),
                "hallucination_flags": fb.get("hallucination_flags", []),
                "missed_sections": fb.get("missed_sections", []),
                "reasoning": fb.get("reasoning", ""),
            }
            for fb in critic_history
        ],
        "errors": state.get("errors", []),
        "fatal_error": state.get("fatal_error"),
    }


async def formatter_node(state: AuditState) -> dict[str, Any]:
    """
    Node E: Compile audit report (JSON + PDF).

    Consumes: findings, critic_feedback, chunks, doc_type, job_id, etc.
    Produces: audit_report_json, audit_report_pdf_bytes, final_status
    """
    job_id = state["job_id"]
    structlog.contextvars.bind_contextvars(job_id=job_id, node="formatter")
    logger.info(
        "formatter_node_start",
        findings_total=len(state.get("findings", [])),
        iterations=state.get("iteration_count", 1),
    )

    errors: list[str] = []

    try:
        # Build JSON report
        report_json = _build_json_report(state)
        final_status = report_json["audit_summary"]["status"]

        # Build PDF report
        try:
            from auditor.reporting.pdf_report import generate_pdf_report
            pdf_bytes = await generate_pdf_report(report_json)
        except Exception as pdf_exc:
            logger.warning("pdf_generation_failed", error=str(pdf_exc))
            errors.append(f"PDF generation failed (JSON report still available): {pdf_exc}")
            pdf_bytes = b""

        logger.info(
            "formatter_node_complete",
            status=final_status,
            findings=report_json["audit_summary"]["total_findings"],
            pdf_size_kb=round(len(pdf_bytes) / 1024, 1),
        )

        return {
            "audit_report_json": report_json,
            "audit_report_pdf_bytes": pdf_bytes,
            "final_status": final_status,
            "errors": errors,
        }

    except Exception as exc:
        logger.exception("formatter_node_error", error=str(exc))
        return {
            "audit_report_json": {
                "job_id": state["job_id"],
                "status": "error",
                "fatal_error": str(exc),
            },
            "audit_report_pdf_bytes": b"",
            "final_status": "error",
            "errors": [f"Formatter failed: {exc}"],
        }
