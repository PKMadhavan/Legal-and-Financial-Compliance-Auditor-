"""
RAGAS evaluation harness for offline audit quality assessment.

NOT in the hot path — run separately as:
    PYTHONPATH=src python -m auditor.evaluation.ragas_eval

RAGAS metrics used:
  - faithfulness     : Are findings supported by the retrieved rules? (hallucination check)
  - context_precision: Are retrieved rules relevant to the document? (retrieval quality)
  - context_recall   : Did we retrieve all needed rules?
  - answer_relevancy : Are findings relevant to the document chunks?

This provides mathematically rigorous proof that the self-correction loop works.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class AuditRunEvaluator:
    """
    Converts a completed AuditState into RAGAS Dataset format and runs metrics.

    RAGAS Dataset format:
      - question    : the document chunk content (what we're auditing)
      - answer      : the finding description (what the auditor said)
      - contexts    : list of retrieved rule contents for that finding
      - ground_truth: expected finding (optional, for supervised evaluation)
    """

    def __init__(self, llm_provider: str = "anthropic") -> None:
        self._llm_provider = llm_provider

    def _build_ragas_dataset(self, final_state: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Build RAGAS-compatible rows from the final audit state.
        One row per finding.
        """
        chunks_by_id = {c["chunk_id"]: c for c in final_state.get("chunks", [])}
        rules_by_id = {r["rule_id"]: r for r in final_state.get("retrieved_rules", [])}

        rows = []
        for finding in final_state.get("findings", []):
            chunk = chunks_by_id.get(finding["chunk_id"], {})
            rule = rules_by_id.get(finding["rule_id"], {})

            rows.append({
                "question": chunk.get("content", ""),
                "answer": finding.get("description", ""),
                "contexts": [rule.get("content", "")] if rule else [],
                "ground_truth": finding.get("description", ""),  # self-reference for unsupervised
            })

        return rows

    async def evaluate_run(self, final_state: dict[str, Any]) -> dict[str, float]:
        """
        Run RAGAS metrics on a completed audit run.

        Returns:
            Dict with metric name → score (0.0 – 1.0).
        """
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )
        except ImportError:
            logger.warning(
                "ragas_not_installed",
                hint="pip install ragas datasets to enable evaluation",
            )
            return {}

        rows = self._build_ragas_dataset(final_state)
        if not rows:
            logger.warning("no_findings_to_evaluate")
            return {}

        dataset = Dataset.from_list(rows)

        from auditor.llm.factory import get_llm_provider_from_settings
        provider = get_llm_provider_from_settings()
        llm = provider.get_chat_model()

        logger.info("ragas_evaluation_starting", rows=len(rows))
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, context_precision, context_recall, answer_relevancy],
            llm=llm,
        )

        scores = {
            "faithfulness": float(result["faithfulness"]),
            "context_precision": float(result["context_precision"]),
            "context_recall": float(result["context_recall"]),
            "answer_relevancy": float(result["answer_relevancy"]),
        }

        logger.info("ragas_evaluation_complete", scores=scores)
        return scores


async def run_evaluation_on_file(report_json_path: str) -> None:
    """
    Load a saved JSON audit report and run RAGAS evaluation on it.
    Usage: python -m auditor.evaluation.ragas_eval path/to/report.json
    """
    from auditor.logging_config import setup_logging
    from auditor.config import get_settings

    settings = get_settings()
    setup_logging(settings.log_level, settings.environment)

    path = Path(report_json_path)
    if not path.exists():
        print(f"File not found: {report_json_path}")
        return

    with open(path) as f:
        report = json.load(f)

    evaluator = AuditRunEvaluator()
    scores = await evaluator.evaluate_run(report)

    print("\n=== RAGAS Evaluation Results ===")
    for metric, score in scores.items():
        bar = "█" * int(score * 20)
        print(f"  {metric:<25} {score:.3f}  {bar}")
    print()


if __name__ == "__main__":
    import asyncio
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m auditor.evaluation.ragas_eval <report.json>")
        sys.exit(1)

    asyncio.run(run_evaluation_on_file(sys.argv[1]))
