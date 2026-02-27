#!/usr/bin/env python3
"""
Seed the Qdrant vector database with compliance rule documents.

This script must be run ONCE before any audit jobs can retrieve compliance rules.
It parses each compliance document in data/compliance_rules/, chunks the text,
embeds it, and upserts into the appropriate Qdrant collection.

Usage:
    # Seed all collections
    python scripts/seed_compliance_db.py

    # Seed a specific collection only
    python scripts/seed_compliance_db.py --collection gdpr_rules

    # Drop and recreate all collections before seeding
    python scripts/seed_compliance_db.py --reset

    # Via Makefile
    make seed
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from auditor.config import get_settings
from auditor.logging_config import setup_logging
from auditor.parsers.factory import get_parser
from auditor.vectorstore.client import ensure_collections_exist, get_qdrant_client
from auditor.vectorstore.collections import COLLECTIONS
from auditor.vectorstore.embeddings import get_embedding_provider
from auditor.vectorstore.retriever import upsert_chunks

import structlog

logger = structlog.get_logger(__name__)

# ---- Mapping: collection → source file(s) ----
BASE_DIR = Path(__file__).parent.parent / "data" / "compliance_rules"

SEED_MAP: dict[str, list[str]] = {
    "gdpr_rules":        [str(BASE_DIR / "gdpr_rules.md")],
    "sox_rules":         [str(BASE_DIR / "sox_requirements.md")],
    "aml_rules":         [str(BASE_DIR / "aml_guidelines.md")],
    "ifrs_rules":        [str(BASE_DIR / "ifrs_standards.md")],
    "legal_rules":       [str(BASE_DIR / "general_legal_rules.md")],
    "contract_standards":[str(BASE_DIR / "contract_standards.md")],
}

# Compliance rules use smaller chunks (500 chars) than document chunks (1000 chars)
# to keep each rule granular for precise retrieval
RULE_CHUNK_SIZE = 500
RULE_CHUNK_OVERLAP = 50


async def seed_one_collection(
    collection_name: str,
    file_paths: list[str],
    embedding_provider: Any,
    client: Any,
) -> int:
    """
    Parse → chunk → embed → upsert one collection.
    Returns number of chunks ingested.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RULE_CHUNK_SIZE,
        chunk_overlap=RULE_CHUNK_OVERLAP,
        separators=["\n## ", "\n\n", "\n", ". ", " "],
    )

    all_chunk_dicts: list[dict] = []

    for file_path in file_paths:
        path = Path(file_path)
        if not path.exists():
            logger.warning("seed_file_not_found", path=file_path)
            continue

        # Detect mime type and parse
        mime = "text/markdown" if path.suffix in (".md", ".markdown") else "text/plain"
        parser = get_parser(mime)
        parsed = await parser.parse(file_path)

        if not parsed["raw_text"]:
            logger.warning("empty_document", path=file_path)
            continue

        raw_chunks = splitter.split_text(parsed["raw_text"])
        logger.info(
            "file_chunked",
            file=path.name,
            chunks=len(raw_chunks),
            collection=collection_name,
        )

        for i, chunk_text in enumerate(raw_chunks):
            # Extract rule_id from heading if present (e.g. "## GDPR-001: ...")
            rule_id = _extract_rule_id(chunk_text) or f"{collection_name}_{path.stem}_{i}"

            all_chunk_dicts.append({
                "rule_id": rule_id,
                "content": chunk_text,
                "source": f"{path.stem}",
                "metadata": {
                    "filename": path.name,
                    "collection": collection_name,
                    "chunk_index": i,
                },
            })

    if not all_chunk_dicts:
        logger.warning("no_chunks_to_upsert", collection=collection_name)
        return 0

    # Embed all chunks
    texts = [c["content"] for c in all_chunk_dicts]
    logger.info("embedding_chunks", count=len(texts), collection=collection_name)
    embeddings = await embedding_provider.embed_texts(texts)

    # Upsert into Qdrant
    count = await upsert_chunks(client, collection_name, all_chunk_dicts, embeddings)
    return count


def _extract_rule_id(text: str) -> str | None:
    """
    Extract rule ID from a Markdown heading like '## GDPR-001: ...' or '## CS-003: ...'.
    Returns None if no rule ID pattern is found.
    """
    import re
    match = re.search(r"##\s+([A-Z]+-\d+(?:-\d+)?)", text)
    return match.group(1) if match else None


async def main(collection_filter: str | None = None, reset: bool = False) -> None:
    settings = get_settings()
    setup_logging(log_level=settings.log_level, environment=settings.environment)

    logger.info(
        "seed_starting",
        reset=reset,
        collection_filter=collection_filter or "all",
        qdrant_host=settings.qdrant_host,
    )

    # Connect to Qdrant
    client = get_qdrant_client()

    # Ensure collections exist (optionally reset)
    await ensure_collections_exist(
        client,
        vector_size=settings.embedding_dimension,
        reset=reset,
    )

    # Load embedding model
    embedding_provider = get_embedding_provider()

    # Determine which collections to seed
    to_seed = (
        {collection_filter: SEED_MAP[collection_filter]}
        if collection_filter
        else SEED_MAP
    )

    if collection_filter and collection_filter not in SEED_MAP:
        logger.error("unknown_collection", collection=collection_filter, valid=list(SEED_MAP))
        sys.exit(1)

    total_chunks = 0
    start = time.monotonic()

    for collection_name, file_paths in to_seed.items():
        logger.info("seeding_collection", collection=collection_name, files=len(file_paths))
        count = await seed_one_collection(
            collection_name=collection_name,
            file_paths=file_paths,
            embedding_provider=embedding_provider,
            client=client,
        )
        total_chunks += count
        logger.info("collection_seeded", collection=collection_name, chunks=count)
        print(f"  ✅ {collection_name:<25} → {count:>4} chunks ingested")

    duration = round(time.monotonic() - start, 1)
    print(f"\n{'─' * 50}")
    print(f"  Total chunks ingested : {total_chunks}")
    print(f"  Elapsed               : {duration}s")
    print(f"  Embedding model       : {settings.embedding_model}")
    print(f"  Qdrant host           : {settings.qdrant_host}:{settings.qdrant_port}")
    print(f"\n  Run 'make up' then GET /ready to verify.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Seed compliance rules into Qdrant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--collection",
        choices=list(SEED_MAP.keys()),
        help="Seed only this specific collection",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate all collections before seeding",
    )
    args = parser.parse_args()

    asyncio.run(main(collection_filter=args.collection, reset=args.reset))


from typing import Any  # noqa: E402
