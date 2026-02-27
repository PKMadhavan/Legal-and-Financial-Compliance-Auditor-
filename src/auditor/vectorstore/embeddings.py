"""
Embedding provider abstraction.
Default: sentence-transformers (local, free, 384-dim).
Alternative: OpenAI text-embedding-3-small (1536-dim, requires API key).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Protocol, runtime_checkable

import structlog

logger = structlog.get_logger(__name__)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for embedding implementations."""

    @property
    def dimension(self) -> int: ...

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbeddings:
    """
    Local embeddings using sentence-transformers.
    Model is loaded once and cached. CPU inference runs in a thread pool
    to avoid blocking the asyncio event loop.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: Any = None  # lazy load
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="embeddings")

    def _load_model(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("loading_embedding_model", model=self._model_name)
            self._model = SentenceTransformer(self._model_name)

    @property
    def dimension(self) -> int:
        return 384  # all-MiniLM-L6-v2 outputs 384-dim vectors

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        loop = asyncio.get_event_loop()
        self._load_model()
        result = await loop.run_in_executor(
            self._executor,
            lambda: self._model.encode(
                texts, convert_to_numpy=True, show_progress_bar=False
            ).tolist(),
        )
        return result  # type: ignore[return-value]

    async def embed_query(self, text: str) -> list[float]:
        results = await self.embed_texts([text])
        return results[0]


class OpenAIEmbeddings:
    """
    OpenAI embeddings using text-embedding-3-small.
    Batches requests to respect API rate limits.
    """

    BATCH_SIZE = 100  # OpenAI accepts up to 2048, but 100 is rate-limit friendly

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self._api_key = api_key
        self._model = model

    @property
    def dimension(self) -> int:
        return 1536  # text-embedding-3-small outputs 1536-dim vectors

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self._api_key)
        all_embeddings: list[list[float]] = []

        # Process in batches
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i : i + self.BATCH_SIZE]
            response = await client.embeddings.create(input=batch, model=self._model)
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    async def embed_query(self, text: str) -> list[float]:
        results = await self.embed_texts([text])
        return results[0]


@lru_cache(maxsize=1)
def get_embedding_provider_cached(provider: str, model: str, api_key: str = "") -> EmbeddingProvider:
    """Return a cached embedding provider instance."""
    if provider == "sentence_transformers":
        return SentenceTransformerEmbeddings(model_name=model)
    if provider == "openai":
        return OpenAIEmbeddings(api_key=api_key, model=model)
    raise ValueError(f"Unknown embedding provider: '{provider}'")


def get_embedding_provider() -> EmbeddingProvider:
    """Convenience: build embedding provider from global settings."""
    from auditor.config import get_settings

    settings = get_settings()
    return get_embedding_provider_cached(
        settings.embedding_provider,
        settings.embedding_model,
        settings.openai_api_key_str if settings.embedding_provider == "openai" else "",
    )


# Needed for type hint inside SentenceTransformerEmbeddings
from typing import Any  # noqa: E402
