"""
Parser factory: returns the correct BaseParser implementation based on MIME type.
"""

from __future__ import annotations

from auditor.parsers.base import BaseParser
from auditor.parsers.docx_parser import DOCXParser
from auditor.parsers.pdf_parser import PDFParser
from auditor.parsers.text_parser import TextParser

_PARSER_MAP: dict[str, type] = {}


def _build_map() -> dict[str, type]:
    mapping: dict[str, type] = {}
    for cls in [PDFParser, DOCXParser, TextParser]:
        for mime in cls.supported_mime_types:
            mapping[mime] = cls
    return mapping


def get_parser(mime_type: str) -> BaseParser:
    """
    Return a parser instance for the given MIME type.

    Args:
        mime_type: The document's MIME type string.

    Returns:
        A parser instance implementing BaseParser.

    Raises:
        ValueError: If the MIME type is not supported.
    """
    global _PARSER_MAP
    if not _PARSER_MAP:
        _PARSER_MAP = _build_map()

    parser_cls = _PARSER_MAP.get(mime_type)
    if parser_cls is None:
        supported = list(_PARSER_MAP.keys())
        raise ValueError(
            f"Unsupported MIME type: '{mime_type}'. Supported: {supported}"
        )
    return parser_cls()


def detect_mime_type(file_path: str, filename: str) -> str:
    """
    Detect MIME type from file extension (fast path) with magic bytes fallback.

    Args:
        file_path: Path to the file on disk.
        filename: Original filename (used for extension detection).

    Returns:
        MIME type string.
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    ext_map = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "doc": "application/msword",
        "txt": "text/plain",
        "md": "text/markdown",
        "markdown": "text/markdown",
    }
    if ext in ext_map:
        return ext_map[ext]

    # Fallback: use python-magic
    try:
        import magic
        return magic.from_file(file_path, mime=True)
    except Exception:
        return "application/octet-stream"
