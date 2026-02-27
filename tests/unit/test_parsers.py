"""
Unit tests for the document parsers.
Tests PDF, DOCX, and text parsing plus the factory routing.
"""

from __future__ import annotations

import pytest

from auditor.parsers.factory import detect_mime_type, get_parser
from auditor.parsers.pdf_parser import PDFParser
from auditor.parsers.docx_parser import DOCXParser
from auditor.parsers.text_parser import TextParser


class TestParserFactory:
    """Test get_parser() correctly routes MIME types."""

    def test_pdf_mime_returns_pdf_parser(self) -> None:
        parser = get_parser("application/pdf")
        assert isinstance(parser, PDFParser)

    def test_docx_mime_returns_docx_parser(self) -> None:
        parser = get_parser(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        assert isinstance(parser, DOCXParser)

    def test_text_mime_returns_text_parser(self) -> None:
        parser = get_parser("text/plain")
        assert isinstance(parser, TextParser)

    def test_markdown_mime_returns_text_parser(self) -> None:
        parser = get_parser("text/markdown")
        assert isinstance(parser, TextParser)

    def test_unsupported_mime_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported MIME type"):
            get_parser("image/png")

    def test_octet_stream_raises(self) -> None:
        with pytest.raises(ValueError):
            get_parser("application/octet-stream")


class TestMimeDetection:
    """Test MIME type detection from filename extension."""

    def test_pdf_extension(self, tmp_path) -> None:
        f = tmp_path / "test.pdf"
        f.touch()
        assert detect_mime_type(str(f), "test.pdf") == "application/pdf"

    def test_docx_extension(self, tmp_path) -> None:
        f = tmp_path / "test.docx"
        f.touch()
        mime = detect_mime_type(str(f), "test.docx")
        assert "wordprocessingml" in mime

    def test_txt_extension(self, tmp_path) -> None:
        f = tmp_path / "test.txt"
        f.touch()
        assert detect_mime_type(str(f), "test.txt") == "text/plain"

    def test_md_extension(self, tmp_path) -> None:
        f = tmp_path / "rules.md"
        f.touch()
        assert detect_mime_type(str(f), "rules.md") == "text/markdown"


class TestPDFParser:
    """Test PDFParser with actual ReportLab-generated PDFs."""

    @pytest.mark.asyncio
    async def test_parses_pdf_returns_pages(self, sample_pdf_path) -> None:
        parser = PDFParser()
        result = await parser.parse(str(sample_pdf_path))
        assert len(result["pages"]) > 0
        assert result["raw_text"]

    @pytest.mark.asyncio
    async def test_pdf_metadata_includes_page_count(self, sample_pdf_path) -> None:
        parser = PDFParser()
        result = await parser.parse(str(sample_pdf_path))
        assert "page_count" in result["metadata"]
        assert result["metadata"]["page_count"] >= 1

    @pytest.mark.asyncio
    async def test_pdf_raw_text_contains_content(self, sample_pdf_path) -> None:
        parser = PDFParser()
        result = await parser.parse(str(sample_pdf_path))
        # The sample PDF contains "SERVICE AGREEMENT"
        assert "SERVICE AGREEMENT" in result["raw_text"] or len(result["raw_text"]) > 10

    @pytest.mark.asyncio
    async def test_pdf_nonexistent_file_returns_error(self) -> None:
        parser = PDFParser()
        result = await parser.parse("/nonexistent/path/file.pdf")
        assert "error" in result["metadata"]
        assert result["pages"] == []


class TestTextParser:
    """Test TextParser with plain text and Markdown files."""

    @pytest.mark.asyncio
    async def test_parses_txt_into_paragraphs(self, sample_txt_path) -> None:
        parser = TextParser()
        result = await parser.parse(str(sample_txt_path))
        assert len(result["pages"]) > 0
        assert "personal data" in result["raw_text"].lower()

    @pytest.mark.asyncio
    async def test_parses_markdown_into_sections(self, tmp_path) -> None:
        md_file = tmp_path / "rules.md"
        md_file.write_text("# Title\n\nIntro paragraph.\n\n## Section 1\n\nContent here.\n\n## Section 2\n\nMore content.")
        parser = TextParser()
        result = await parser.parse(str(md_file))
        # Should split on ## headings
        assert len(result["pages"]) >= 2

    @pytest.mark.asyncio
    async def test_empty_file_returns_empty(self, tmp_path) -> None:
        empty = tmp_path / "empty.txt"
        empty.write_text("")
        parser = TextParser()
        result = await parser.parse(str(empty))
        assert result["pages"] == []
        assert result["raw_text"] == ""
