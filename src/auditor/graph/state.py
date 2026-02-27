"""
LangGraph State schema for the audit workflow.

Design principles:
- All fields use TypedDict so LangGraph can serialize/deserialize state.
- List fields use Annotated[list, operator.add] so partial updates from
  each node ACCUMULATE rather than overwrite — critical for the critic
  loop where findings from multiple iterations must all be preserved.
- Scalar fields (confidence score, iteration count) are plain TypedDict
  fields — last write wins semantics.
- document_raw_bytes is cleared after parsing to avoid carrying large
  byte payloads through the entire graph.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional

from typing_extensions import TypedDict


# ---- Nested data structures ----
# These travel inside the state lists and must be JSON-serializable.

class DocumentChunk(TypedDict):
    """A single text chunk extracted from the source document."""

    chunk_id: str          # UUID4 string
    doc_id: str            # parent document identifier (job_id)
    content: str           # raw chunk text
    metadata: dict[str, Any]  # page_number, section, doc_type, source_path, char_offset


class RetrievedRule(TypedDict):
    """A compliance rule retrieved from Qdrant via similarity search."""

    rule_id: str           # unique rule identifier (from Qdrant payload)
    content: str           # the rule text
    source: str            # e.g. "gdpr_art_17", "sox_s302", "contract_standards_3_2"
    score: float           # cosine similarity score from Qdrant (0.0 – 1.0)
    collection: str        # which Qdrant collection it came from


class Finding(TypedDict):
    """A compliance discrepancy flagged by the Auditor agent."""

    finding_id: str        # UUID4 string
    chunk_id: str          # which DocumentChunk triggered this finding
    rule_id: str           # which RetrievedRule was violated
    severity: Literal["critical", "high", "medium", "low", "info"]
    description: str       # auditor's natural-language explanation
    evidence: str          # verbatim quoted text from the document chunk
    suggested_fix: str     # concrete remediation recommendation
    iteration: int         # which audit loop iteration produced this finding


class CriticFeedback(TypedDict):
    """Quality assessment from the Critic agent for one audit iteration."""

    iteration: int
    confidence_score: float          # 0.0 – 1.0; below 0.85 triggers another loop
    hallucination_flags: list[str]   # finding_ids suspected as hallucinations
    missed_sections: list[str]       # chunk_ids the auditor did not address
    relevance_issues: list[str]      # finding_ids where the cited rule is not relevant
    severity_issues: list[str]       # finding_ids with miscalibrated severity
    reasoning: str                   # critic's chain-of-thought explanation
    approved: bool                   # True when confidence_score >= threshold


# ---- The Graph State ----

class AuditState(TypedDict):
    """
    Global state that travels through the LangGraph audit workflow.

    Each node receives the full state and returns a partial dict.
    LangGraph merges partial updates using the Annotated reducers:
      - Annotated[list, operator.add]  → appends new items
      - Plain fields                   → last write wins (overwrite)
    """

    # --- Identity ---
    job_id: str
    user_id: Optional[str]

    # --- Input ---
    document_path: str
    document_mime_type: str
    document_raw_bytes: Optional[bytes]          # cleared after Node A parses

    # --- Node A: Router/Parser outputs ---
    doc_type: Optional[Literal[
        "contract",
        "financial_statement",
        "regulatory_filing",
        "policy",
        "unknown",
    ]]
    chunks: Annotated[list[DocumentChunk], operator.add]

    # --- Node B: Retriever outputs ---
    retrieved_rules: Annotated[list[RetrievedRule], operator.add]

    # --- Node C: Auditor outputs ---
    findings: Annotated[list[Finding], operator.add]  # accumulates across all loop iterations

    # --- Node D: Critic outputs ---
    critic_feedback: Annotated[list[CriticFeedback], operator.add]
    current_confidence: float        # plain — overwritten by critic each iteration
    iteration_count: int             # plain — incremented by auditor

    # --- Control flow ---
    max_iterations: int              # hard upper bound (always 3)
    should_continue: bool            # set by critic; read by conditional edge

    # --- Node E: Formatter outputs ---
    audit_report_json: Optional[dict[str, Any]]
    audit_report_pdf_bytes: Optional[bytes]
    final_status: Optional[Literal["pass", "fail", "warning", "error"]]

    # --- Error tracking ---
    errors: Annotated[list[str], operator.add]  # non-fatal errors accumulate
    fatal_error: Optional[str]                  # if set, graph exits to formatter immediately
