"""
Plain text and Markdown document parser.
Splits by double-newlines (paragraphs) or Markdown headings.
"""

from __future__ import annotations

import re
from typing import Any

from auditor.parsers.base import ParsedDocument


class TextParser:
    """Parse plain text (.txt) and Markdown (.md) files."""

    supported_mime_types: list[str] = [
        "text/plain",
        "text/markdown",
        "text/x-markdown",
    ]

    async def parse(self, file_path: str) -> ParsedDocument:
        metadata: dict[str, Any] = {
            "source_path": file_path,
            "parser": "text",
        }

        try:
            with open(file_path, encoding="utf-8", errors="replace") as f:
                raw_text = f.read()

            pages = self._split_into_sections(raw_text, file_path)
            metadata["section_count"] = len(pages)
            metadata["char_count"] = len(raw_text)

        except Exception as exc:
            metadata["error"] = f"Parse error: {exc}"
            pages = []
            raw_text = ""

        return ParsedDocument(pages=pages, raw_text=raw_text, metadata=metadata)

    def _split_into_sections(self, text: str, file_path: str) -> list[str]:
        """
        For Markdown: split on heading lines (## Section).
        For plain text: split on double newlines (paragraphs).
        """
        is_markdown = file_path.endswith((".md", ".markdown"))

        if is_markdown:
            # Split on Markdown headings (# , ## , ###)
            sections = re.split(r"\n(?=#{1,3} )", text)
        else:
            # Split on two or more blank lines
            sections = re.split(r"\n{2,}", text)

        return [s.strip() for s in sections if s.strip()]
