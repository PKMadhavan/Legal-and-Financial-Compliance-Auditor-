"""
Node A: Router/Parser

Responsibilities:
  1. Parse the document (PDF/DOCX/TXT/MD) into text chunks.
  2. Apply recursive character text splitting.
  3. Classify the document type using the LLM (5-shot classification).
  4. Return chunks and doc_type as partial state update.

Error strategy: any exception → append to errors[], return empty chunks.
The downstream nodes handle empty chunks gracefully.
"""

from __future__ import annotations

import uuid
from typing import Any

import structlog
from langchain_text_splitters import RecursiveCharacterTextSplitter

from auditor.config import get_settings
from auditor.graph.state import AuditState, DocumentChunk
from auditor.llm.factory import get_llm_provider_from_settings
from auditor.parsers.factory import get_parser
from auditor.parsers.base import ParsedDocument

logger = structlog.get_logger(__name__)

_DOC_TYPE_PROMPT = """You are a document classifier. Based on the document excerpt below,
classify it as exactly one of these types:
- contract: legal agreements, NDAs, service agreements, employment contracts
- financial_statement: balance sheets, income statements, cash flow, 10-K, 10-Q filings
- regulatory_filing: SEC filings, regulatory submissions, compliance reports
- policy: internal policies, procedures, guidelines, terms of service
- unknown: cannot determine from the available text

Document excerpt (first 2000 characters):
{excerpt}

Respond with ONLY one word from the list above. No explanation."""


async def router_node(state: AuditState) -> dict[str, Any]:
    """
    Node A: Parse document and classify its type.

    Consumes: document_path, document_mime_type
    Produces: doc_type, chunks, document_raw_bytes (cleared)
    """
    job_id = state["job_id"]
    errors: list[str] = []

    structlog.contextvars.bind_contextvars(job_id=job_id, node="router")
    logger.info("router_node_start", path=state["document_path"])

    try:
        settings = get_settings()

        # 1. Parse document
        parser = get_parser(state["document_mime_type"])
        parsed: ParsedDocument = await parser.parse(state["document_path"])

        if not parsed["pages"]:
            errors.append("Document produced no text pages — check the file format")
            return {
                "doc_type": "unknown",
                "chunks": [],
                "document_raw_bytes": None,
                "errors": errors,
            }

        # 2. Chunk the text
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        raw_chunks = splitter.split_text(parsed["raw_text"])

        # 3. Classify document type
        doc_type = await _classify_document_type(parsed["raw_text"][:2000])

        # 4. Build DocumentChunk objects
        chunks: list[DocumentChunk] = [
            DocumentChunk(
                chunk_id=str(uuid.uuid4()),
                doc_id=job_id,
                content=chunk_text,
                metadata={
                    "source_path": state["document_path"],
                    "doc_type": doc_type,
                    "chunk_index": idx,
                    **{k: v for k, v in parsed["metadata"].items() if v is not None},
                },
            )
            for idx, chunk_text in enumerate(raw_chunks)
        ]

        logger.info(
            "router_node_complete",
            doc_type=doc_type,
            chunk_count=len(chunks),
            page_count=len(parsed["pages"]),
        )

        return {
            "doc_type": doc_type,
            "chunks": chunks,
            "document_raw_bytes": None,  # free memory
            "errors": errors,
        }

    except Exception as exc:
        logger.exception("router_node_error", error=str(exc))
        return {
            "doc_type": "unknown",
            "chunks": [],
            "document_raw_bytes": None,
            "errors": [f"Router node failed: {exc}"],
        }


async def _classify_document_type(excerpt: str) -> str:
    """
    Use the LLM to classify the document type.
    Falls back to 'unknown' if the LLM call fails or returns invalid output.
    """
    valid_types = {"contract", "financial_statement", "regulatory_filing", "policy", "unknown"}

    try:
        provider = get_llm_provider_from_settings()
        llm = provider.get_chat_model()
        prompt = _DOC_TYPE_PROMPT.format(excerpt=excerpt[:2000])
        response = await llm.ainvoke(prompt)
        doc_type = response.content.strip().lower()  # type: ignore[union-attr]

        if doc_type in valid_types:
            return doc_type

        logger.warning("invalid_doc_type_from_llm", raw=doc_type)
        return "unknown"

    except Exception as exc:
        logger.warning("doc_type_classification_failed", error=str(exc))
        return "unknown"
