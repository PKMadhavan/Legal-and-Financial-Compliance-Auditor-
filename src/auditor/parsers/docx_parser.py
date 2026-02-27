"""
DOCX document parser using python-docx.
Preserves section headings and paragraph structure.
"""

from __future__ import annotations

import asyncio
from typing import Any

from auditor.parsers.base import ParsedDocument


class DOCXParser:
    """Parse Microsoft Word (.docx) files using python-docx."""

    supported_mime_types: list[str] = [
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
    ]

    async def parse(self, file_path: str) -> ParsedDocument:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._extract_sync, file_path)

    def _extract_sync(self, file_path: str) -> ParsedDocument:
        from docx import Document  # python-docx
        from docx.oxml.ns import qn

        metadata: dict[str, Any] = {
            "source_path": file_path,
            "parser": "python-docx",
        }
        sections: list[str] = []
        current_section: list[str] = []

        try:
            doc = Document(file_path)

            # Extract core properties
            props = doc.core_properties
            metadata.update(
                {
                    "title": props.title or None,
                    "author": props.author or None,
                    "created": str(props.created) if props.created else None,
                    "paragraph_count": len(doc.paragraphs),
                }
            )

            for para in doc.paragraphs:
                text = para.text.strip()
                if not text:
                    continue

                style_name = para.style.name if para.style else ""

                # New section on heading styles
                if style_name.startswith("Heading"):
                    if current_section:
                        sections.append("\n".join(current_section))
                        current_section = []
                    current_section.append(f"## {text}")
                else:
                    current_section.append(text)

            if current_section:
                sections.append("\n".join(current_section))

            # Extract tables
            for table in doc.tables:
                table_rows: list[str] = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    table_rows.append(" | ".join(cells))
                if table_rows:
                    sections.append("[TABLE]\n" + "\n".join(table_rows))

            metadata["section_count"] = len(sections)

        except Exception as exc:
            metadata["error"] = f"Parse error: {exc}"

        raw_text = "\n\n".join(sections)
        return ParsedDocument(pages=sections, raw_text=raw_text, metadata=metadata)
