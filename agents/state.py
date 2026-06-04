"""
agents/state.py
TypedDict that travels through every node of the LangGraph workflow.
"""
from __future__ import annotations
from typing import TypedDict, List, Dict, Any, Optional


class Task(TypedDict):
    """One atomic research sub-task produced by the Planner."""
    id: str                  # e.g. "task_1"
    type: str                # web_search | doc_retrieval | analyze
    description: str         # human-readable description
    query: str               # search / analysis query string
    status: str              # pending | running | done | failed
    result: Optional[str]    # populated by Executor
    sources: List[str]       # URLs or doc references


class ResearchState(TypedDict):
    """Full mutable state of one research run."""
    # ── Input ──────────────────────────────────────────────────────────────
    query: str                        # original user query
    uploaded_docs: List[str]          # paths of user-uploaded files

    # ── Planning ───────────────────────────────────────────────────────────
    plan: List[Task]                  # task list from Planner
    current_task_index: int           # pointer for the executor loop

    # ── Execution ──────────────────────────────────────────────────────────
    task_results: List[Dict[str, Any]]  # accumulated results
    memory_context: List[str]           # relevant memory snippets injected

    # ── Synthesis ──────────────────────────────────────────────────────────
    section_summaries: List[Dict[str, str]]   # [{title, content, sources}]
    final_report: str                          # rendered Markdown report

    # ── Meta ───────────────────────────────────────────────────────────────
    status: str         # planning | executing | summarising | done | error
    errors: List[str]
    run_id: str
