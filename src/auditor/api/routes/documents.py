"""
Document management endpoints.

POST /api/v1/documents/ingest              → load compliance doc into Qdrant
GET  /api/v1/documents/collections         → list all collections with counts
DELETE /api/v1/documents/{collection}/{id} → remove document from collection
"""

from __future__ import annotations

import base64
import os
import tempfile
import uuid
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, status

from auditor.api.models.requests import DocumentIngestRequest
from auditor.api.models.responses import (
    CollectionInfoResponse,
    CollectionsListResponse,
    DocumentIngestResponse,
)
from auditor.config import get_settings
from auditor.parsers.factory import detect_mime_type, get_parser
from auditor.vectorstore.client import get_qdrant_client
from auditor.vectorstore.collections import COLLECTIONS
from auditor.vectorstore.embeddings import get_embedding_provider
from auditor.vectorstore.retriever import upsert_chunks

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/ingest",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest compliance document into Qdrant",
)
async def ingest_compliance_document(
    request: DocumentIngestRequest,
) -> DocumentIngestResponse:
    """
    Parse a compliance document and load its chunks into the specified Qdrant collection.
    Idempotent: re-ingesting the same document replaces existing vectors.
    """
    if request.collection not in COLLECTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown collection '{request.collection}'. Valid: {list(COLLECTIONS)}",
        )

    document_id = str(uuid.uuid4())
    logger.info(
        "document_ingest_start",
        collection=request.collection,
        filename=request.filename,
        doc_id=document_id,
    )

    # Decode and save to temp file
    try:
        raw_bytes = base64.b64decode(request.content_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 content: {exc}")

    settings = get_settings()
    with tempfile.NamedTemporaryFile(
        suffix=f"_{request.filename}", delete=False
    ) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        mime_type = detect_mime_type(tmp_path, request.filename)
        parser = get_parser(mime_type)
        parsed = await parser.parse(tmp_path)

        if not parsed["pages"]:
            raise HTTPException(status_code=422, detail="Document produced no text content")

        # Chunk the text (smaller chunks for compliance rules → more precise retrieval)
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        raw_chunks = splitter.split_text(parsed["raw_text"])

        # Build chunk dicts for Qdrant
        chunk_dicts = [
            {
                "rule_id": f"{document_id}_chunk_{i}",
                "content": chunk_text,
                "source": request.source_label or request.filename,
                "metadata": {
                    "document_id": document_id,
                    "filename": request.filename,
                    "collection": request.collection,
                    "chunk_index": i,
                    **request.metadata,
                },
            }
            for i, chunk_text in enumerate(raw_chunks)
        ]

        # Embed all chunks
        embedding_provider = get_embedding_provider()
        texts = [c["content"] for c in chunk_dicts]
        embeddings = await embedding_provider.embed_texts(texts)

        # Upsert into Qdrant
        client = get_qdrant_client()
        count = await upsert_chunks(client, request.collection, chunk_dicts, embeddings)

        logger.info(
            "document_ingest_complete",
            collection=request.collection,
            doc_id=document_id,
            chunks=count,
        )

        return DocumentIngestResponse(
            document_id=document_id,
            collection=request.collection,
            chunks_ingested=count,
            message=f"Successfully ingested {count} chunks into '{request.collection}'",
        )

    finally:
        os.unlink(tmp_path)


@router.get(
    "/collections",
    response_model=CollectionsListResponse,
    summary="List all Qdrant collections",
)
async def list_collections() -> CollectionsListResponse:
    """Returns all Qdrant collections with their vector counts."""
    client = get_qdrant_client()
    collection_infos: list[CollectionInfoResponse] = []
    total = 0

    for name, config in COLLECTIONS.items():
        try:
            info = await client.get_collection(name)
            count = info.vectors_count or 0
        except Exception:
            count = 0

        total += count
        collection_infos.append(
            CollectionInfoResponse(
                name=name,
                vector_count=count,
                description=config.get("description", ""),
            )
        )

    return CollectionsListResponse(collections=collection_infos, total_vectors=total)


@router.delete(
    "/{collection}/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove a document from a collection",
)
async def delete_document(collection: str, document_id: str) -> None:
    """Remove all vectors for a given document_id from a collection."""
    if collection not in COLLECTIONS:
        raise HTTPException(status_code=404, detail=f"Collection '{collection}' not found")

    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_qdrant_client()
    try:
        await client.delete(
            collection_name=collection,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
        )
        logger.info("document_deleted", collection=collection, document_id=document_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {exc}")
