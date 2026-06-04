"""
agents/executor.py
Executor Agent – runs one task at a time using the ReAct pattern.

For each task the executor:
  1. Retrieves relevant memory context.
  2. Chooses and calls the appropriate tool (web_search / doc_retrieval / analyze).
  3. Optionally reflects and re-queries if the first result is insufficient.
  4. Stores a summary in memory and advances the task pointer.

LangGraph node: receives state, returns partial update dict.
"""
from __future__ import annotations
import logging
from typing import Any, Dict, List

import openai

import config
from agents.state import ResearchState, Task
from memory.agent_memory import AgentMemory
from tools.web_search import web_search, format_results
from tools.summarizer import map_reduce_summarise
from memory.vector_store import query_similar, collection_count

logger = logging.getLogger(__name__)

_client: openai.OpenAI | None = None
_memory: AgentMemory | None = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(
            api_key=config.LLM_API_KEY or "ollama",
            base_url=config.LLM_BASE_URL if config.LLM_BASE_URL else None
        )
    return _client


def _get_memory(run_id: str) -> AgentMemory:
    global _memory
    if _memory is None or _memory.run_id != run_id:
        _memory = AgentMemory(run_id=run_id)
    return _memory


# ── Tool implementations ───────────────────────────────────────────────────
def _run_web_search(task: Task, memory_context: str) -> Dict[str, Any]:
    results = web_search(task["query"])
    formatted = format_results(results)
    sources = [r.url for r in results if r.url]

    # Summarise the raw results
    texts = [f"{r.title}\n{r.snippet}" for r in results]
    summary = map_reduce_summarise(texts, topic=task["description"])

    return {
        "raw": formatted,
        "summary": summary,
        "sources": sources,
    }


def _run_doc_retrieval(task: Task, memory_context: str) -> Dict[str, Any]:
    if collection_count("documents") == 0:
        return {
            "raw": "No documents indexed yet.",
            "summary": "No documents available for retrieval.",
            "sources": [],
        }
    chunks = query_similar(task["query"], collection_name="documents", n_results=6)
    if not chunks:
        return {
            "raw": "No relevant document chunks found.",
            "summary": "No relevant content found in uploaded documents.",
            "sources": [],
        }
    texts = [c["text"] for c in chunks]
    sources = list({c["source"] for c in chunks})
    summary = map_reduce_summarise(texts, topic=task["description"])
    return {
        "raw": "\n---\n".join(texts),
        "summary": summary,
        "sources": sources,
    }


def _run_analyze(task: Task, memory_context: str, prior_results: List[Dict]) -> Dict[str, Any]:
    """
    Synthesise all prior task results using the LLM.
    This is the final 'reduce' step.
    """
    prior_summaries = "\n\n".join(
        f"[Task: {r['task_description']}]\n{r['summary']}"
        for r in prior_results
        if r.get("summary")
    )
    prompt = (
        f"{memory_context}\n\n"
        f"Prior research results:\n{prior_summaries[:5000]}\n\n"
        f"Task: {task['query']}\n\n"
        f"Provide a thorough, well-structured analysis that synthesises all the "
        f"above findings.  Highlight key themes, facts, controversies, and gaps."
    )
    try:
        resp = _get_client().chat.completions.create(
            model=config.EXECUTOR_MODEL,
            max_tokens=1200,
            messages=[{"role": "user", "content": prompt}],
        )
        analysis = resp.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("Analyze step failed: %s", exc)
        analysis = prior_summaries[:800]

    return {
        "raw": analysis,
        "summary": analysis,
        "sources": [],
    }


# ── ReAct reflection ──────────────────────────────────────────────────────
def _reflect_and_maybe_retry(
    task: Task,
    result: Dict[str, Any],
    memory_context: str,
) -> Dict[str, Any]:
    """
    Ask the LLM: 'Is this result sufficient?'
    If not, run a refined web search and merge.
    """
    summary = result.get("summary", "")
    if len(summary) > 200 or task["type"] == "analyze":
        return result  # Good enough – skip reflection

    prompt = (
        f"I searched for '{task['query']}' and got:\n{summary}\n\n"
        f"Is this sufficient to answer the question? "
        f"If not, provide a better search query (one line, no explanation). "
        f"If sufficient, respond with only: SUFFICIENT"
    )
    try:
        resp = _get_client().chat.completions.create(
            model=config.EXECUTOR_MODEL,
            max_tokens=80,
            messages=[{"role": "user", "content": prompt}],
        )
        reflection = resp.choices[0].message.content.strip()
    except Exception:
        return result

    if "SUFFICIENT" in reflection.upper() or not reflection:
        return result

    # Retry with refined query
    logger.info("Executor: retrying with refined query: %r", reflection[:80])
    retry_results = web_search(reflection, max_results=config.MAX_SEARCH_RESULTS)
    extra_texts = [f"{r.title}\n{r.snippet}" for r in retry_results]
    combined_texts = [result.get("raw", ""), *extra_texts]
    new_summary = map_reduce_summarise(combined_texts, topic=task["description"])
    extra_sources = [r.url for r in retry_results if r.url]
    return {
        "raw": result.get("raw", "") + "\n" + format_results(retry_results),
        "summary": new_summary,
        "sources": result.get("sources", []) + extra_sources,
    }


# ── LangGraph node ─────────────────────────────────────────────────────────
def executor_node(state: ResearchState) -> Dict[str, Any]:
    """
    Execute the current task (state['current_task_index']) and advance the pointer.
    """
    plan = state["plan"]
    idx = state["current_task_index"]

    if idx >= len(plan):
        # All tasks done – signal summariser
        return {"status": "summarising"}

    task: Task = plan[idx]
    run_id = state.get("run_id", "default")
    memory = _get_memory(run_id)

    logger.info("Executor: [%d/%d] %s — %r", idx + 1, len(plan), task["type"], task["description"])

    # Retrieve relevant memories
    mem_ctx = memory.format_context(task["query"])

    # ── Tool dispatch ──────────────────────────────────────────────────────
    try:
        if task["type"] == "web_search":
            tool_result = _run_web_search(task, mem_ctx)
        elif task["type"] == "doc_retrieval":
            tool_result = _run_doc_retrieval(task, mem_ctx)
        elif task["type"] == "analyze":
            tool_result = _run_analyze(task, mem_ctx, state.get("task_results", []))
        else:
            tool_result = _run_web_search(task, mem_ctx)  # default

        # Reflection / retry for shallow results
        tool_result = _reflect_and_maybe_retry(task, tool_result, mem_ctx)
        status = "done"

    except Exception as exc:
        logger.error("Executor task %s failed: %s", task["id"], exc)
        tool_result = {
            "raw": f"Error: {exc}",
            "summary": f"This task could not be completed due to an error: {exc}",
            "sources": [],
        }
        status = "failed"

    # ── Store result ───────────────────────────────────────────────────────
    result_entry = {
        "task_id": task["id"],
        "task_description": task["description"],
        "task_type": task["type"],
        "query": task["query"],
        "summary": tool_result["summary"],
        "raw": tool_result.get("raw", ""),
        "sources": tool_result.get("sources", []),
        "status": status,
    }

    # Update plan task status
    updated_plan = list(plan)
    updated_plan[idx] = {**task, "status": status, "result": tool_result["summary"]}

    # Persist to memory
    memory.add_task_result(task["id"], task["description"], tool_result["summary"])

    updated_results = state.get("task_results", []) + [result_entry]
    updated_errors = list(state.get("errors", []))
    if status == "failed":
        updated_errors.append(f"{task['id']}: {tool_result['summary']}")

    return {
        "plan": updated_plan,
        "current_task_index": idx + 1,
        "task_results": updated_results,
        "memory_context": (state.get("memory_context") or []) + [tool_result["summary"]],
        "errors": updated_errors,
        "status": "executing" if idx + 1 < len(plan) else "summarising",
    }
