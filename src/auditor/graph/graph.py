"""
LangGraph graph definition: the self-correcting audit workflow.

Graph topology:
    START → router → retriever → auditor → critic ──────────────────→ formatter → END
                                              ↑          (score≥0.85)
                                              └── critic ─────────────(score<0.85, iter<3)

The conditional edge after the critic node is the core "self-correction" mechanism:
  - If confidence < 0.85 AND iterations < max  → loop back to auditor with feedback
  - If confidence >= 0.85 OR iterations >= max → proceed to formatter
  - If fatal_error is set                       → always proceed to formatter

The graph is compiled once at app startup and reused across all audit jobs.
LangGraph's MemorySaver checkpointer enables mid-graph state inspection.
"""

from __future__ import annotations

from typing import Literal

import structlog
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from auditor.graph.nodes.auditor import auditor_node
from auditor.graph.nodes.critic import critic_node
from auditor.graph.nodes.formatter import formatter_node
from auditor.graph.nodes.retriever import retriever_node
from auditor.graph.nodes.router import router_node
from auditor.graph.state import AuditState

logger = structlog.get_logger(__name__)


def should_loop_or_finish(state: AuditState) -> Literal["auditor", "formatter"]:
    """
    Conditional edge function evaluated after every critic_node execution.

    Routing rules (evaluated in priority order):
      1. fatal_error set          → formatter  (unrecoverable error, produce error report)
      2. iteration_count >= max   → formatter  (hard cap prevents infinite loops)
      3. current_confidence ≥ 0.85 → formatter (quality gate passed, proceed)
      4. else                     → auditor    (loop back with critic feedback injected)

    Note: iteration_count has already been incremented by auditor_node before
    critic_node runs, so the comparison is against max_iterations directly.
    """
    if state.get("fatal_error"):
        logger.info(
            "routing_to_formatter",
            reason="fatal_error",
            job_id=state.get("job_id"),
        )
        return "formatter"

    iteration_count = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)

    if iteration_count >= max_iterations:
        logger.info(
            "routing_to_formatter",
            reason="max_iterations_reached",
            iteration=iteration_count,
            max=max_iterations,
            job_id=state.get("job_id"),
        )
        return "formatter"

    confidence = state.get("current_confidence", 0.0)
    from auditor.config import get_settings
    threshold = get_settings().confidence_threshold

    if confidence >= threshold:
        logger.info(
            "routing_to_formatter",
            reason="quality_gate_passed",
            confidence=confidence,
            threshold=threshold,
            job_id=state.get("job_id"),
        )
        return "formatter"

    logger.info(
        "routing_to_auditor",
        reason="low_confidence",
        confidence=confidence,
        threshold=threshold,
        iteration=iteration_count,
        job_id=state.get("job_id"),
    )
    return "auditor"


def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph audit workflow.

    Returns a compiled StateGraph with a MemorySaver checkpointer,
    enabling mid-graph state snapshots for debugging and job status tracking.
    """
    builder = StateGraph(AuditState)

    # Register all nodes
    builder.add_node("router", router_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("auditor", auditor_node)
    builder.add_node("critic", critic_node)
    builder.add_node("formatter", formatter_node)

    # Linear edges
    builder.add_edge(START, "router")
    builder.add_edge("router", "retriever")
    builder.add_edge("retriever", "auditor")
    builder.add_edge("auditor", "critic")

    # The self-correction conditional edge
    builder.add_conditional_edges(
        "critic",
        should_loop_or_finish,
        {
            "auditor": "auditor",    # loop back with critic feedback
            "formatter": "formatter",  # proceed to report generation
        },
    )

    builder.add_edge("formatter", END)

    # Compile with in-memory checkpointer for job state tracking
    memory = MemorySaver()
    compiled = builder.compile(checkpointer=memory)

    logger.info("graph_compiled", nodes=["router", "retriever", "auditor", "critic", "formatter"])
    return compiled
