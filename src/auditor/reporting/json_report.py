"""
JSON audit report utilities.
The structured JSON report is the primary machine-readable output.
"""

from __future__ import annotations

import json
from typing import Any


def serialize_report(report: dict[str, Any], indent: int = 2) -> str:
    """Serialize the audit report dict to a formatted JSON string."""
    return json.dumps(report, indent=indent, ensure_ascii=False, default=str)


def get_severity_emoji(severity: str) -> str:
    return {
        "critical": "🔴",
        "high": "🟠",
        "medium": "🟡",
        "low": "🔵",
        "info": "⚪",
    }.get(severity, "⚪")


def get_status_emoji(status: str) -> str:
    return {
        "pass": "✅",
        "warning": "⚠️",
        "fail": "❌",
        "error": "💥",
    }.get(status, "❓")
