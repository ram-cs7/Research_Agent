"""
agents/graph.py
Assembles the full LangGraph StateGraph:

  START → planner → executor (loop) → summariser → reporter → END

Conditional edge: after each executor step, check if more tasks remain.
"""
from __future__ import annotations
import logging
from typing import Any, Dict, List

import config
from agents.state import ResearchState
from agents.planner import planner_node
from agents.executor import executor_node
from tools.summarizer import map_reduce_summarise
from report.generator import reporter_node

from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)


# ── Summariser node ────────────────────────────────────────────────────────
def summariser_node(state: ResearchState) -> Dict[str, Any]:
    """
    Aggregate all task results into per-section summaries.
    Each result becomes one report section.
    """
    logger.info("Summariser: building section summaries")
    task_results = state.get("task_results", [])
    sections: List[Dict[str, str]] = []

    for result in task_results:
        if result.get("task_type") == "analyze":
            # The analyze task is the executive summary
            sections.append({
                "title": "Synthesis & Analysis",
                "content": result.get("summary", ""),
                "sources": result.get("sources", []),
            })
        else:
            sections.append({
                "title": result.get("task_description", "Findings"),
                "content": result.get("summary", ""),
                "sources": result.get("sources", []),
            })

    return {
        "section_summaries": sections,
        "status": "reporting",
    }


# ── Routing logic ──────────────────────────────────────────────────────────
def _should_continue(state: ResearchState) -> str:
    """Route after executor: loop back or move to summariser."""
    idx = state.get("current_task_index", 0)
    plan = state.get("plan", [])
    if idx < len(plan):
        return "execute"
    return "summarise"


# ── Graph builder ──────────────────────────────────────────────────────────
def build_graph() -> Any:
    """Build and compile the LangGraph research workflow."""
    workflow = StateGraph(ResearchState)

    # Register nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("summariser", summariser_node)
    workflow.add_node("reporter", reporter_node)

    # Entry point
    workflow.set_entry_point("planner")

    # Planner → Executor
    workflow.add_edge("planner", "executor")

    # Executor: conditional loop
    workflow.add_conditional_edges(
        "executor",
        _should_continue,
        {
            "execute": "executor",
            "summarise": "summariser",
        },
    )

    # Summariser → Reporter → END
    workflow.add_edge("summariser", "reporter")
    workflow.add_edge("reporter", END)

    return workflow.compile()


# Eager compilation (re-used across requests)
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_research(
    query: str,
    uploaded_docs: List[str] | None = None,
    callbacks=None,
) -> ResearchState:
    """
    Public entry point.  Run the full research pipeline and return final state.
    """
    config.validate()
    graph = get_graph()

    initial_state: ResearchState = {
        "query": query,
        "uploaded_docs": uploaded_docs or [],
        "plan": [],
        "current_task_index": 0,
        "task_results": [],
        "memory_context": [],
        "section_summaries": [],
        "final_report": "",
        "status": "planning",
        "errors": [],
        "run_id": "",
    }

    config_dict = {}
    if callbacks:
        config_dict["callbacks"] = callbacks

    final_state = graph.invoke(initial_state, config=config_dict if config_dict else None)
    return final_state
