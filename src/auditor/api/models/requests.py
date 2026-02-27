"""
Pydantic request models for all FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class AuditJobRequest(BaseModel):
    """Submit a document for compliance auditing."""

    filename: str = Field(
        ...,
        description="Original filename including extension (e.g. contract.pdf)",
        examples=["service_agreement.pdf"],
    )
    content_base64: str = Field(
        ...,
        description="Base64-encoded document content",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional caller identity for audit trail",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional key-value metadata attached to the audit job",
    )

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        allowed_extensions = {".pdf", ".docx", ".doc", ".txt", ".md", ".markdown"}
        ext = "." + v.lower().rsplit(".", 1)[-1] if "." in v else ""
        if ext not in allowed_extensions:
            raise ValueError(
                f"Unsupported file extension '{ext}'. Allowed: {allowed_extensions}"
            )
        return v

    @field_validator("content_base64")
    @classmethod
    def validate_content(cls, v: str) -> str:
        if not v or len(v) < 10:
            raise ValueError("content_base64 must be a non-empty base64 string")
        return v


class DocumentIngestRequest(BaseModel):
    """Ingest a compliance rule document into a Qdrant collection."""

    collection: str = Field(
        ...,
        description="Target Qdrant collection name",
        examples=["gdpr_rules"],
    )
    filename: str = Field(
        ...,
        description="Original filename including extension",
    )
    content_base64: str = Field(
        ...,
        description="Base64-encoded document content",
    )
    source_label: str = Field(
        default="",
        description="Human-readable source label (e.g. 'GDPR Article 17')",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata stored as Qdrant payload",
    )
