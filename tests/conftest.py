"""
Shared pytest fixtures for the Legal/Financial Auditor test suite.

Key fixtures:
  - sample_pdf_path       : minimal valid PDF via ReportLab
  - sample_docx_path      : minimal valid DOCX via python-docx
  - sample_txt_path       : plain text compliance snippet
  - mock_qdrant_client    : AsyncMock of Qdrant with pre-canned search results
  - mock_llm_provider     : patches LLM calls to return deterministic responses
  - base_audit_state      : fully initialised AuditState for testing nodes
  - test_app              : FastAPI TestClient with mocked dependencies
"""

from __future__ import annotations

import asyncio
import base64
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---- File fixture helpers ----

@pytest.fixture(scope="session")
def sample_pdf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a minimal valid PDF using ReportLab."""
    try:
        from reportlab.pdfgen import canvas as rl_canvas

        tmp = tmp_path_factory.mktemp("docs")
        path = tmp / "sample_contract.pdf"
        c = rl_canvas.Canvas(str(path))
        c.drawString(72, 750, "SERVICE AGREEMENT")
        c.drawString(72, 730, "This Agreement is governed by the laws of California.")
        c.drawString(72, 710, "The interest rate shall be 25% per annum.")
        c.drawString(72, 690, "Either party may terminate without notice.")
        c.drawString(72, 670, "Liability is unlimited for all damages.")
        c.drawString(72, 650, "Payment terms: Net 90 days.")
        c.drawString(72, 630, "Confidentiality obligations last 6 months.")
        c.save()
        return path
    except ImportError:
        pytest.skip("reportlab not installed")


@pytest.fixture(scope="session")
def sample_docx_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a minimal valid DOCX using python-docx."""
    try:
        from docx import Document

        tmp = tmp_path_factory.mktemp("docs")
        path = tmp / "sample_financial.docx"
        doc = Document()
        doc.add_heading("Q3 Financial Report", 0)
        doc.add_paragraph("Revenue recognized upon contract signing (not delivery).")
        doc.add_paragraph("Off-balance sheet liabilities: $50 million (undisclosed).")
        doc.add_paragraph("CEO has not certified the financial statements this quarter.")
        doc.save(str(path))
        return path
    except ImportError:
        pytest.skip("python-docx not installed")


@pytest.fixture(scope="session")
def sample_txt_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a plain text document for testing."""
    tmp = tmp_path_factory.mktemp("docs")
    path = tmp / "privacy_policy.txt"
    path.write_text(
        "Privacy Policy\n\n"
        "We collect personal data including name, email, and location.\n"
        "Data is retained indefinitely with no deletion option.\n"
        "We share data with third parties without user consent.\n"
        "Users cannot access or correct their personal data.\n"
    )
    return path


@pytest.fixture
def sample_pdf_base64(sample_pdf_path: Path) -> str:
    return base64.b64encode(sample_pdf_path.read_bytes()).decode()


# ---- Mock Qdrant ----

MOCK_RULES = [
    {
        "rule_id": "CS-001",
        "content": "Every contract must contain an explicit governing law clause.",
        "source": "contract_standards",
        "score": 0.92,
        "collection": "contract_standards",
    },
    {
        "rule_id": "CS-006",
        "content": "Termination for cause requires 30 days notice and cure period.",
        "source": "contract_standards",
        "score": 0.88,
        "collection": "contract_standards",
    },
    {
        "rule_id": "LEGAL-007",
        "content": "Interest rates must comply with applicable usury laws. Maximum allowable interest rates vary by jurisdiction.",
        "source": "general_legal_rules",
        "score": 0.85,
        "collection": "legal_rules",
    },
    {
        "rule_id": "CS-003",
        "content": "Contracts must explicitly state liability caps. Standard practice requires a cap equal to the greater of total contract value or $500,000.",
        "source": "contract_standards",
        "score": 0.83,
        "collection": "contract_standards",
    },
]


@pytest.fixture
def mock_qdrant_client() -> AsyncMock:
    """AsyncMock mimicking Qdrant client that returns pre-canned search results."""
    from qdrant_client.models import ScoredPoint

    client = AsyncMock()

    # Mock search to return pre-canned rules
    def _make_scored_point(rule: dict[str, Any]) -> ScoredPoint:
        return ScoredPoint(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, rule["rule_id"])),
            version=0,
            score=rule["score"],
            payload=rule,
            vector=None,
        )

    client.search.return_value = [_make_scored_point(r) for r in MOCK_RULES[:2]]
    client.get_collections.return_value = MagicMock(collections=[])
    client.create_collection.return_value = None
    client.upsert.return_value = None
    return client


# ---- Mock LLM Provider ----

@pytest.fixture
def mock_auditor_response() -> dict[str, Any]:
    """Pre-canned auditor LLM response."""
    return {
        "findings": [
            {
                "rule_id": "CS-001",
                "chunk_id": "PLACEHOLDER",  # will be replaced with real chunk_id
                "severity": "high",
                "description": "The contract lacks an explicit governing law clause.",
                "evidence": "This Agreement is governed by the laws of California.",
                "suggested_fix": "Add a dedicated 'Governing Law' section explicitly stating the applicable jurisdiction.",
            },
            {
                "rule_id": "LEGAL-007",
                "chunk_id": "PLACEHOLDER",
                "severity": "critical",
                "description": "The stated interest rate of 25% per annum likely exceeds California usury limits.",
                "evidence": "The interest rate shall be 25% per annum.",
                "suggested_fix": "Reduce the interest rate to comply with California usury law (maximum 10% per annum for non-exempt lenders).",
            },
        ],
        "analysis_notes": "Two significant compliance issues identified.",
    }


@pytest.fixture
def mock_critic_response() -> dict[str, Any]:
    """Pre-canned critic LLM response approving the audit."""
    return {
        "hallucination_flags": [],
        "missed_sections": [],
        "relevance_issues": [],
        "severity_issues": [],
        "reasoning": "All findings cite valid rule_ids from the provided rules list. Both findings are supported by direct evidence from the document. Coverage is complete.",
    }


@pytest.fixture
def mock_llm(mock_auditor_response: dict, mock_critic_response: dict):
    """
    Patches the LLM provider to return deterministic responses.
    Auditor calls → AuditorResponse; Critic calls → CriticOutput.
    """
    from auditor.graph.nodes.auditor import AuditorResponse
    from auditor.graph.nodes.critic import CriticOutput
    from auditor.llm.anthropic_provider import AnthropicProvider

    mock_provider = MagicMock(spec=AnthropicProvider)

    auditor_resp = AuditorResponse(**mock_auditor_response)
    critic_resp = CriticOutput(**mock_critic_response)

    # Create a structured LLM mock that returns appropriate response based on call
    call_count = {"n": 0}

    async def mock_ainvoke(messages: Any, **kwargs: Any) -> Any:
        call_count["n"] += 1
        # Even calls = auditor, odd calls = critic (alternating)
        return auditor_resp if call_count["n"] % 2 == 1 else critic_resp

    mock_chat_model = AsyncMock()
    mock_chat_model.with_structured_output.return_value = mock_chat_model
    mock_chat_model.ainvoke = mock_ainvoke

    mock_provider.get_chat_model.return_value = mock_chat_model
    mock_provider.get_model_name.return_value = "claude-opus-4-6-mock"

    with patch("auditor.llm.factory.get_llm_provider_from_settings", return_value=mock_provider):
        yield mock_provider


# ---- Base AuditState ----

@pytest.fixture
def base_audit_state(sample_pdf_path: Path) -> dict[str, Any]:
    """A fully initialised AuditState dict for testing individual nodes."""
    from auditor.graph.state import AuditState, DocumentChunk, RetrievedRule

    job_id = str(uuid.uuid4())
    chunk_id_1 = str(uuid.uuid4())
    chunk_id_2 = str(uuid.uuid4())

    return {
        "job_id": job_id,
        "user_id": None,
        "document_path": str(sample_pdf_path),
        "document_mime_type": "application/pdf",
        "document_raw_bytes": None,
        "doc_type": "contract",
        "chunks": [
            DocumentChunk(
                chunk_id=chunk_id_1,
                doc_id=job_id,
                content="This Agreement is governed by the laws of California. The interest rate shall be 25% per annum.",
                metadata={"chunk_index": 0, "doc_type": "contract"},
            ),
            DocumentChunk(
                chunk_id=chunk_id_2,
                doc_id=job_id,
                content="Either party may terminate without notice. Liability is unlimited for all damages.",
                metadata={"chunk_index": 1, "doc_type": "contract"},
            ),
        ],
        "retrieved_rules": [
            RetrievedRule(**{**r, "chunk_id": chunk_id_1})
            if "chunk_id" in r else RetrievedRule(**r)
            for r in MOCK_RULES
        ],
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


# ---- FastAPI TestClient ----

@pytest.fixture
def test_app(mock_qdrant_client: AsyncMock):
    """FastAPI TestClient with Qdrant mocked out."""
    from httpx import AsyncClient

    with patch("auditor.vectorstore.client.get_qdrant_client", return_value=mock_qdrant_client), \
         patch("auditor.vectorstore.client.ping_qdrant", return_value=True), \
         patch("auditor.vectorstore.client.ensure_collections_exist", return_value=None):
        from auditor.api.app import create_app
        app = create_app()
        yield app
