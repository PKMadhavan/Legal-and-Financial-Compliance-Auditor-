"""
Qdrant retriever: similarity search and document upsert operations.
All operations are async.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct

from auditor.vectorstore.embeddings import EmbeddingProvider

logger = structlog.get_logger(__name__)

UPSERT_BATCH_SIZE = 100  # Qdrant recommends batches for large uploads


async def similarity_search(
    client: AsyncQdrantClient,
    collection_name: str,
    query_vector: list[float],
    top_k: int = 20,
    score_threshold: float = 0.70,
    filter_payload: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Perform async similarity search in a Qdrant collection.

    Returns list of dicts with: rule_id, content, source, score, collection.
    Only results with score >= score_threshold are returned.

    Args:
        client: AsyncQdrantClient instance.
        collection_name: Target Qdrant collection.
        query_vector: Embedding vector for the query.
        top_k: Maximum number of results to return.
        score_threshold: Minimum cosine similarity score.
        filter_payload: Optional Qdrant payload filter conditions.

    Returns:
        List of matching rule dicts sorted by score descending.
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    qdrant_filter = None
    if filter_payload:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filter_payload.items()
        ]
        qdrant_filter = Filter(must=conditions)

    try:
        results = await client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        )
    except Exception as exc:
        logger.warning(
            "qdrant_search_failed",
            collection=collection_name,
            error=str(exc),
        )
        return []

    return [
        {
            "rule_id": str(point.payload.get("rule_id", point.id)),  # type: ignore
            "content": str(point.payload.get("content", "")),  # type: ignore
            "source": str(point.payload.get("source", "")),  # type: ignore
            "score": float(point.score),
            "collection": collection_name,
        }
        for point in results
    ]


async def multi_collection_search(
    client: AsyncQdrantClient,
    collections: list[str],
    query_vector: list[float],
    top_k: int = 20,
    score_threshold: float = 0.70,
) -> list[dict[str, Any]]:
    """
    Search multiple Qdrant collections in parallel and merge results.
    Deduplicates by rule_id, keeping the highest score per rule.

    Returns:
        Deduplicated list sorted by score descending, capped at top_k.
    """
    tasks = [
        similarity_search(
            client, collection, query_vector, top_k, score_threshold
        )
        for collection in collections
    ]
    results_per_collection = await asyncio.gather(*tasks, return_exceptions=True)

    # Flatten and deduplicate
    seen: dict[str, dict[str, Any]] = {}
    for result in results_per_collection:
        if isinstance(result, Exception):
            logger.warning("collection_search_exception", error=str(result))
            continue
        for item in result:
            rule_id = item["rule_id"]
            if rule_id not in seen or item["score"] > seen[rule_id]["score"]:
                seen[rule_id] = item

    # Sort by score desc, cap at top_k
    return sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:top_k]


async def upsert_chunks(
    client: AsyncQdrantClient,
    collection_name: str,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """
    Upsert document chunks (with embeddings) into a Qdrant collection.

    Args:
        client: AsyncQdrantClient instance.
        collection_name: Target Qdrant collection.
        chunks: List of chunk dicts with at least: rule_id, content, source, metadata.
        embeddings: Embedding vectors matching chunks by index.

    Returns:
        Number of points upserted.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must match"
        )

    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.get("rule_id", str(i)))),
            vector=embedding,
            payload={
                "rule_id": chunk.get("rule_id", f"chunk_{i}"),
                "content": chunk.get("content", ""),
                "source": chunk.get("source", ""),
                **chunk.get("metadata", {}),
            },
        )
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    total = 0
    for i in range(0, len(points), UPSERT_BATCH_SIZE):
        batch = points[i : i + UPSERT_BATCH_SIZE]
        await client.upsert(collection_name=collection_name, points=batch, wait=True)
        total += len(batch)
        logger.debug("upserted_batch", collection=collection_name, count=len(batch))

    return total
