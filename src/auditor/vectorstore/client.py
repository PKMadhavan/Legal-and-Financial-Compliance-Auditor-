"""
Qdrant async client singleton.
Creates and caches the AsyncQdrantClient.
Also provides collection initialization utilities.
"""

from __future__ import annotations

from functools import lru_cache

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams

from auditor.vectorstore.collections import ALL_COLLECTION_NAMES, COLLECTIONS

logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def _get_qdrant_client_sync(host: str, port: int, api_key: str | None) -> AsyncQdrantClient:
    """Create and cache the Qdrant async client."""
    return AsyncQdrantClient(
        host=host,
        port=port,
        api_key=api_key,
        timeout=30,
        check_compatibility=False,
    )


def get_qdrant_client() -> AsyncQdrantClient:
    """Return the cached AsyncQdrantClient built from global settings."""
    from auditor.config import get_settings

    settings = get_settings()
    return _get_qdrant_client_sync(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key_str,
    )


async def ensure_collections_exist(
    client: AsyncQdrantClient,
    vector_size: int = 384,
    reset: bool = False,
) -> None:
    """
    Create all required Qdrant collections if they don't already exist.
    If reset=True, drops and recreates them (use only in dev/seed scenarios).

    Args:
        client: AsyncQdrantClient instance.
        vector_size: Embedding dimension from settings.
        reset: Whether to drop existing collections before recreating.
    """
    response = await client.get_collections()
    existing = {c.name for c in response.collections}

    for name in ALL_COLLECTION_NAMES:
        if reset and name in existing:
            await client.delete_collection(name)
            existing.discard(name)
            logger.info("collection_dropped", collection=name)

        if name not in existing:
            await client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                    on_disk=True,  # store vectors on disk for memory efficiency
                ),
                on_disk_payload=True,
            )
            logger.info("collection_created", collection=name)
        else:
            logger.debug("collection_exists", collection=name)


async def ping_qdrant(client: AsyncQdrantClient) -> bool:
    """
    Check Qdrant connectivity. Returns True if reachable, False otherwise.
    Used by the /ready health endpoint.
    """
    try:
        await client.get_collections()
        return True
    except Exception as exc:
        logger.warning("qdrant_ping_failed", error=str(exc))
        return False
