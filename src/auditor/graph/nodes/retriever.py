"""
Node B: RAG Retriever

Responsibilities:
  1. Embed document chunks using the configured embedding provider.
  2. Select target Qdrant collections based on doc_type.
  3. Run parallel similarity searches across all target collections.
  4. Deduplicate and return top-K rules as retrieved_rules.

Performance: all Qdrant searches run concurrently with asyncio.gather.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from auditor.config import get_settings
from auditor.graph.state import AuditState, DocumentChunk, RetrievedRule
from auditor.vectorstore.client import get_qdrant_client
from auditor.vectorstore.collections import get_collections_for_doc_type
from auditor.vectorstore.embeddings import get_embedding_provider
from auditor.vectorstore.retriever import multi_collection_search

logger = structlog.get_logger(__name__)


async def retriever_node(state: AuditState) -> dict[str, Any]:
    """
    Node B: Embed chunks and retrieve relevant compliance rules from Qdrant.

    Consumes: chunks, doc_type
    Produces: retrieved_rules
    """
    job_id = state["job_id"]
    structlog.contextvars.bind_contextvars(job_id=job_id, node="retriever")
    logger.info("retriever_node_start", chunk_count=len(state["chunks"]))

    errors: list[str] = []
    retrieved_rules: list[RetrievedRule] = []

    try:
        if not state["chunks"]:
            logger.warning("retriever_no_chunks")
            return {"retrieved_rules": [], "errors": errors}

        settings = get_settings()
        embedding_provider = get_embedding_provider()
        client = get_qdrant_client()
        collections = get_collections_for_doc_type(state.get("doc_type"))

        logger.info(
            "retriever_collections_selected",
            doc_type=state.get("doc_type"),
            collections=collections,
        )

        # Embed all chunks in parallel (batch call)
        chunk_texts = [chunk["content"] for chunk in state["chunks"]]
        chunk_embeddings = await embedding_provider.embed_texts(chunk_texts)

        # Search Qdrant for each chunk's embedding concurrently
        search_tasks = [
            multi_collection_search(
                client=client,
                collections=collections,
                query_vector=embedding,
                top_k=settings.retrieval_top_k,
                score_threshold=settings.retrieval_score_threshold,
            )
            for embedding in chunk_embeddings
        ]

        results_per_chunk = await asyncio.gather(*search_tasks, return_exceptions=True)

        # Aggregate and deduplicate across all chunks
        seen_rule_ids: set[str] = set()
        for result in results_per_chunk:
            if isinstance(result, Exception):
                errors.append(f"Chunk search failed: {result}")
                continue
            for item in result:
                if item["rule_id"] not in seen_rule_ids:
                    seen_rule_ids.add(item["rule_id"])
                    retrieved_rules.append(
                        RetrievedRule(
                            rule_id=item["rule_id"],
                            content=item["content"],
                            source=item["source"],
                            score=item["score"],
                            collection=item["collection"],
                        )
                    )

        # Sort by score descending, cap at top_k * 2 (plenty for auditor)
        retrieved_rules.sort(key=lambda r: r["score"], reverse=True)
        max_rules = settings.retrieval_top_k * 2
        retrieved_rules = retrieved_rules[:max_rules]

        logger.info(
            "retriever_node_complete",
            rules_retrieved=len(retrieved_rules),
            errors_count=len(errors),
        )

    except Exception as exc:
        logger.exception("retriever_node_error", error=str(exc))
        errors.append(f"Retriever node failed: {exc}")

    return {"retrieved_rules": retrieved_rules, "errors": errors}
