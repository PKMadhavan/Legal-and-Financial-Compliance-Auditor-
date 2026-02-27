"""
PDF document parser using PyMuPDF (fitz).
Extracts text page-by-page, handles encrypted PDFs gracefully,
and preserves tabular structure where possible.
"""

from __future__ import annotations

import asyncio
from typing import Any

from auditor.parsers.base import ParsedDocument


class PDFParser:
    """Parse PDF files using PyMuPDF (fitz). Thread-safe, async-compatible."""

    supported_mime_types: list[str] = ["application/pdf"]

    async def parse(self, file_path: str) -> ParsedDocument:
        """
        Extract text from all pages of a PDF.

        Uses run_in_executor to avoid blocking the event loop since
        fitz operations are synchronous/CPU-bound.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._extract_sync, file_path)

    def _extract_sync(self, file_path: str) -> ParsedDocument:
        import fitz  # PyMuPDF

        metadata: dict[str, Any] = {
            "source_path": file_path,
            "parser": "pymupdf",
        }
        pages: list[str] = []

        try:
            doc = fitz.open(file_path)

            # Handle encrypted PDF
            if doc.is_encrypted:
                if not doc.authenticate(""):
                    metadata["error"] = "PDF is encrypted and could not be decrypted"
                    doc.close()
                    return ParsedDocument(pages=[], raw_text="", metadata=metadata)

            metadata.update(
                {
                    "title": doc.metadata.get("title", "").strip() or None,
                    "author": doc.metadata.get("author", "").strip() or None,
                    "page_count": len(doc),
                    "subject": doc.metadata.get("subject", "").strip() or None,
                }
            )

            for page_num, page in enumerate(doc, start=1):
                # Extract plain text; "text" mode preserves reading order
                text = page.get_text("text").strip()

                # Also try to extract tables as text if page has them
                # fitz detects tables via tab-stop positions
                tables_text = self._extract_tables(page)
                if tables_text:
                    text = f"{text}\n\n[TABLES]\n{tables_text}"

                if text:
                    pages.append(f"[Page {page_num}]\n{text}")

            doc.close()

        except Exception as exc:
            metadata["error"] = f"Parse error: {exc}"

        raw_text = "\n\n".join(pages)
        return ParsedDocument(pages=pages, raw_text=raw_text, metadata=metadata)

    def _extract_tables(self, page: Any) -> str:
        """
        Attempt to extract tabular data as structured text.
        Returns empty string if no tables detected.
        """
        try:
            # fitz 1.23+ supports page.find_tables()
            tables = page.find_tables()
            if not tables or not tables.tables:
                return ""

            rows: list[str] = []
            for table in tables.tables:
                for row in table.extract():
                    cells = [str(c or "").strip() for c in row]
                    rows.append(" | ".join(cells))
            return "\n".join(rows)
        except Exception:
            return ""
