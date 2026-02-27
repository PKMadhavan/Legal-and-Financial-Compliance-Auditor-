"""
Qdrant collection definitions and document-type routing.
Each compliance domain has its own collection for targeted retrieval.
"""

from __future__ import annotations

from typing import Any

# ---- Collection Registry ----

COLLECTIONS: dict[str, dict[str, Any]] = {
    "legal_rules": {
        "description": "General legal compliance rules and case law precedents",
        "vector_size": 384,   # updated at runtime from settings.embedding_dimension
        "distance": "Cosine",
    },
    "contract_standards": {
        "description": "Contract drafting standards, boilerplate requirements, clause libraries",
        "vector_size": 384,
        "distance": "Cosine",
    },
    "sox_rules": {
        "description": "Sarbanes-Oxley Act sections 302, 404, 906 requirements",
        "vector_size": 384,
        "distance": "Cosine",
    },
    "gdpr_rules": {
        "description": "GDPR articles, recitals, and supervisory authority guidance",
        "vector_size": 384,
        "distance": "Cosine",
    },
    "aml_rules": {
        "description": "Anti-Money Laundering and Know-Your-Customer guidelines (FATF, FinCEN)",
        "vector_size": 384,
        "distance": "Cosine",
    },
    "ifrs_rules": {
        "description": "IFRS and US GAAP accounting standards",
        "vector_size": 384,
        "distance": "Cosine",
    },
}

ALL_COLLECTION_NAMES: list[str] = list(COLLECTIONS.keys())

# ---- Document Type → Collection Routing ----
# Maps the detected document type to the relevant collections.
# Keeps retrieval targeted — searching all collections for a contract
# would pollute results with irrelevant IFRS accounting rules.

DOC_TYPE_COLLECTION_MAP: dict[str, list[str]] = {
    "contract": ["legal_rules", "contract_standards"],
    "financial_statement": ["sox_rules", "ifrs_rules", "aml_rules"],
    "regulatory_filing": ["sox_rules", "gdpr_rules", "legal_rules"],
    "policy": ["gdpr_rules", "legal_rules"],
    "unknown": ALL_COLLECTION_NAMES,  # search everything if type cannot be determined
}


def get_collections_for_doc_type(doc_type: str | None) -> list[str]:
    """
    Return the list of Qdrant collection names to search for a given document type.

    Args:
        doc_type: Classified document type from the router node.

    Returns:
        List of collection names to query.
    """
    return DOC_TYPE_COLLECTION_MAP.get(doc_type or "unknown", ALL_COLLECTION_NAMES)
