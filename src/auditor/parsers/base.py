"""
Base protocol and shared data types for document parsers.
All parsers must implement the BaseParser protocol.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol, runtime_checkable

from typing_extensions import TypedDict


class ParsedDocument(TypedDict):
    """Normalized output from any document parser."""

    pages: list[str]           # one string per page/section
    raw_text: str              # full concatenated text
    metadata: dict[str, Any]  # title, author, page_count, source_path, etc.


@runtime_checkable
class BaseParser(Protocol):
    """Protocol that all document parsers must satisfy."""

    supported_mime_types: list[str]

    async def parse(self, file_path: str) -> ParsedDocument:
        """
        Parse a document file and return structured text.

        Args:
            file_path: Absolute path to the document file.

        Returns:
            ParsedDocument with pages, raw_text, and metadata.

        Raises:
            ValueError: If the file cannot be read or is invalid.
        """
        ...


async def run_sync_in_executor(func: Any, *args: Any) -> Any:
    """
    Run a synchronous (blocking) function in a thread pool executor
    so it doesn't block the asyncio event loop.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, func, *args)
