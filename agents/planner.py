"""
agents/planner.py
Planner Agent – uses an LLM to decompose a research query into an ordered
list of atomic tasks (web_search | doc_retrieval | analyze).

LangGraph node signature: receives ResearchState, returns partial update dict.
"""
from __future__ import annotations
import json
import logging
import re
import uuid
from typing import Any, Dict, List

import openai

import config
from agents.state import ResearchState, Task

logger = logging.getLogger(__name__)

_client: openai.OpenAI | None = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(
            api_key=config.LLM_API_KEY or "ollama",
            base_url=config.LLM_BASE_URL if config.LLM_BASE_URL else None
        )
    return _client


PLANNER_SYSTEM = """
You are a research planning agent.  Your job is to break a user's research query
into an ordered list of concrete, atomic tasks that, when completed, will produce
a comprehensive research report.

Return ONLY a valid JSON array of task objects.  No prose, no markdown fences.

Each task object must have exactly these fields:
{
  "type": "web_search" | "doc_retrieval" | "analyze",
  "description": "Short human-readable label",
  "query": "The exact search query or analysis prompt to use"
}

Rules:
- Maximum {max_tasks} tasks.
- Start with 1-2 broad web_search tasks to establish context.
- Add targeted web_search tasks for specific sub-topics.
- Include doc_retrieval tasks ONLY if the user has uploaded documents.
- End with 1 analyze task to synthesise everything.
- Keep each query specific and actionable (max 120 chars).
- Order tasks logically – earlier results inform later tasks.
""".strip()


def _parse_plan(raw: str, has_docs: bool) -> List[Task]:
    """Extract the JSON array from the LLM response and build Task objects."""
    # Strip any accidental markdown fences
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract the first [...] block
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse plan JSON: {raw[:200]}")
        items = json.loads(match.group())

    tasks: List[Task] = []
    for i, item in enumerate(items):
        task_type = item.get("type", "web_search")
        # Skip doc_retrieval if no docs were uploaded
        if task_type == "doc_retrieval" and not has_docs:
            continue
        tasks.append(Task(
            id=f"task_{i + 1}",
            type=task_type,
            description=item.get("description", ""),
            query=item.get("query", ""),
            status="pending",
            result=None,
            sources=[],
        ))
    return tasks[: config.MAX_TASKS_PER_PLAN]


# ── LangGraph node ─────────────────────────────────────────────────────────
def planner_node(state: ResearchState) -> Dict[str, Any]:
    """
    Receives the initial state and returns an updated state with a task plan.
    """
    query = state["query"]
    has_docs = bool(state.get("uploaded_docs"))
    logger.info("Planner: building plan for: %r", query)

    system_prompt = PLANNER_SYSTEM.replace("{max_tasks}", str(config.MAX_TASKS_PER_PLAN))
    user_prompt = (
        f"Research query: {query}\n"
        f"Uploaded documents available: {'yes' if has_docs else 'no'}"
    )

    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        resp = _get_client().chat.completions.create(
            model=config.PLANNER_MODEL,
            max_tokens=1500,
            messages=messages,
        )
        raw = resp.choices[0].message.content
        plan = _parse_plan(raw, has_docs)
    except Exception as exc:
        logger.error("Planner failed: %s", exc)
        # Fallback minimal plan
        plan = [
            Task(
                id="task_1",
                type="web_search",
                description="General research",
                query=query,
                status="pending",
                result=None,
                sources=[],
            ),
            Task(
                id="task_2",
                type="analyze",
                description="Synthesise findings",
                query=f"Synthesise all findings about: {query}",
                status="pending",
                result=None,
                sources=[],
            ),
        ]

    logger.info("Planner produced %d tasks", len(plan))
    for t in plan:
        logger.info("  [%s] %s — %r", t["type"], t["id"], t["description"])

    return {
        "plan": plan,
        "current_task_index": 0,
        "status": "executing",
        "task_results": [],
        "section_summaries": [],
        "errors": [],
        "run_id": str(uuid.uuid4())[:8],
    }
