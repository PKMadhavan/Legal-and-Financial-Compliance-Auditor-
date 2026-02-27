"""
PDF audit report generator using ReportLab.

Produces a professional audit report with:
  - Cover page with job metadata and executive summary
  - Severity-coded findings table (red=critical, orange=high, yellow=medium, blue=low)
  - Critic feedback history (iteration quality scores)
  - Footer with generation timestamp and job ID
"""

from __future__ import annotations

import asyncio
import io
from datetime import datetime
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# ---- Colour palette ----
_COLOURS = {
    "critical": (0.85, 0.15, 0.15),   # red
    "high":     (0.95, 0.50, 0.10),   # orange
    "medium":   (0.95, 0.80, 0.10),   # yellow
    "low":      (0.20, 0.50, 0.85),   # blue
    "info":     (0.70, 0.70, 0.70),   # grey
    "pass":     (0.10, 0.65, 0.30),   # green
    "fail":     (0.85, 0.15, 0.15),   # red
    "warning":  (0.95, 0.60, 0.10),   # amber
    "error":    (0.50, 0.10, 0.10),   # dark red
    "header":   (0.13, 0.27, 0.49),   # navy
    "row_alt":  (0.95, 0.96, 0.98),   # light blue-grey
}

_STATUS_LABELS = {
    "pass":    "COMPLIANT",
    "warning": "WARNINGS",
    "fail":    "NON-COMPLIANT",
    "error":   "ERROR",
}


def _make_pdf_sync(report: dict[str, Any]) -> bytes:
    """
    Synchronous ReportLab PDF generation.
    Run in executor to avoid blocking the event loop.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=f"Audit Report – {report.get('job_id', '')}",
        author="Legal/Financial Auditor AI",
    )

    styles = getSampleStyleSheet()
    story: list[Any] = []

    # ---- Helper styles ----
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=20,
                        textColor=colors.HexColor("#1f2d4a"), spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13,
                        textColor=colors.HexColor("#1f2d4a"), spaceBefore=12, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9, leading=13)
    small = ParagraphStyle("Small", parent=styles["Normal"], fontSize=8, textColor=colors.grey)
    center = ParagraphStyle("Center", parent=styles["Normal"], fontSize=10, alignment=TA_CENTER)

    def c(rgb: tuple[float, float, float]) -> colors.Color:
        return colors.Color(*rgb)

    summary = report.get("audit_summary", {})
    status = summary.get("status", "unknown")
    status_colour = c(_COLOURS.get(status, (0.5, 0.5, 0.5)))
    doc_info = report.get("document", {})
    generated_at = report.get("generated_at", datetime.utcnow().isoformat())[:19].replace("T", " ")

    # ---- Cover / Header ----
    story.append(Paragraph("LEGAL & FINANCIAL COMPLIANCE AUDIT REPORT", h1))
    story.append(HRFlowable(width="100%", thickness=2, color=c(_COLOURS["header"])))
    story.append(Spacer(1, 0.3 * cm))

    meta_data = [
        ["Job ID", report.get("job_id", "—")],
        ["Generated", generated_at + " UTC"],
        ["Document Type", doc_info.get("type", "unknown").replace("_", " ").title()],
        ["Total Chunks", str(doc_info.get("total_chunks", 0))],
        ["Iterations", str(summary.get("total_iterations", 1))],
        ["Confidence Score", f"{summary.get('final_confidence_score', 0):.1%}"],
    ]
    meta_table = Table(meta_data, colWidths=[4 * cm, 12 * cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (0, -1), c(_COLOURS["header"])),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, c(_COLOURS["row_alt"])]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.5 * cm))

    # ---- Status banner ----
    status_label = _STATUS_LABELS.get(status, status.upper())
    banner_data = [[Paragraph(f"<b>AUDIT STATUS: {status_label}</b>", center)]]
    banner = Table(banner_data, colWidths=[16 * cm])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), status_colour),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ROUNDEDCORNERS", [4]),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.4 * cm))

    # ---- Executive Summary ----
    story.append(Paragraph("Executive Summary", h2))
    counts = summary.get("findings_count", {})
    summary_data = [
        ["Severity", "Count"],
        ["🔴 Critical", str(counts.get("critical", 0))],
        ["🟠 High",     str(counts.get("high", 0))],
        ["🟡 Medium",   str(counts.get("medium", 0))],
        ["🔵 Low",      str(counts.get("low", 0))],
        ["⚪ Info",     str(counts.get("info", 0))],
        ["Total",       str(summary.get("total_findings", 0))],
    ]
    sev_colours_map = {
        1: c(_COLOURS["critical"]),
        2: c(_COLOURS["high"]),
        3: c(_COLOURS["medium"]),
        4: c(_COLOURS["low"]),
        5: c(_COLOURS["info"]),
    }
    sum_table = Table(summary_data, colWidths=[8 * cm, 8 * cm])
    sum_table_style = [
        ("BACKGROUND", (0, 0), (-1, 0), c(_COLOURS["header"])),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
    ]
    for row_idx, row_colour in sev_colours_map.items():
        sum_table_style.append(("TEXTCOLOR", (0, row_idx), (0, row_idx), row_colour))
    sum_table.setStyle(TableStyle(sum_table_style))
    story.append(sum_table)
    story.append(Spacer(1, 0.5 * cm))

    # ---- Findings Table ----
    findings = report.get("findings", [])
    if findings:
        story.append(Paragraph("Detailed Findings", h2))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        story.append(Spacer(1, 0.2 * cm))

        for i, finding in enumerate(findings, start=1):
            sev = finding.get("severity", "info")
            sev_colour = c(_COLOURS.get(sev, _COLOURS["info"]))

            # Finding header row
            header_data = [[
                Paragraph(f"<b>#{i} — {sev.upper()}</b>", ParagraphStyle(
                    "FH", fontSize=10, textColor=colors.white,
                    fontName="Helvetica-Bold"
                )),
                Paragraph(f"<b>Rule: {finding.get('rule_id', '')}</b>", ParagraphStyle(
                    "FH2", fontSize=8, textColor=colors.white,
                    fontName="Helvetica"
                )),
            ]]
            header_table = Table(header_data, colWidths=[8 * cm, 8 * cm])
            header_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), sev_colour),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(header_table)

            detail_data = [
                [Paragraph("<b>Description</b>", body),
                 Paragraph(finding.get("description", ""), body)],
                [Paragraph("<b>Evidence</b>", body),
                 Paragraph(f'<i>"{finding.get("evidence", "")[:300]}"</i>', body)],
                [Paragraph("<b>Suggested Fix</b>", body),
                 Paragraph(finding.get("suggested_fix", ""), body)],
            ]
            detail_table = Table(detail_data, colWidths=[3.5 * cm, 12.5 * cm])
            detail_table.setStyle(TableStyle([
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, c(_COLOURS["row_alt"])]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(detail_table)
            story.append(Spacer(1, 0.25 * cm))

    else:
        story.append(Paragraph("Detailed Findings", h2))
        story.append(Paragraph(
            "✅ No compliance issues were identified in this document.", body
        ))
        story.append(Spacer(1, 0.4 * cm))

    # ---- Critic History ----
    critic_history = report.get("critic_feedback_history", [])
    if critic_history:
        story.append(Paragraph("Quality Assurance History", h2))
        crit_header = [["Iteration", "Confidence", "Approved", "Hallucinations", "Missed Sections"]]
        crit_rows = [
            [
                str(fb.get("iteration", i)),
                f"{fb.get('confidence_score', 0):.1%}",
                "✅ Yes" if fb.get("approved") else "❌ No",
                str(len(fb.get("hallucination_flags", []))),
                str(len(fb.get("missed_sections", []))),
            ]
            for i, fb in enumerate(critic_history)
        ]
        crit_data = crit_header + crit_rows
        crit_table = Table(crit_data, colWidths=[2.5*cm, 3*cm, 3*cm, 3.5*cm, 4*cm])
        crit_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), c(_COLOURS["header"])),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c(_COLOURS["row_alt"])]),
        ]))
        story.append(crit_table)
        story.append(Spacer(1, 0.4 * cm))

    # ---- Errors ----
    errs = report.get("errors", [])
    if errs:
        story.append(Paragraph("Processing Notes", h2))
        for err in errs:
            story.append(Paragraph(f"• {err}", small))
        story.append(Spacer(1, 0.3 * cm))

    # ---- Footer ----
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
    story.append(Paragraph(
        f"Generated by Legal/Financial Auditor AI | Job ID: {report.get('job_id')} | {generated_at} UTC",
        small,
    ))

    doc.build(story)
    return buffer.getvalue()


async def generate_pdf_report(report: dict[str, Any]) -> bytes:
    """
    Generate a PDF audit report from the JSON report dict.
    Runs synchronous ReportLab code in a thread executor.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _make_pdf_sync, report)
