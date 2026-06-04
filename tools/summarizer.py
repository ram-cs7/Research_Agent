"""
tools/summarizer.py
Map-Reduce summarisation using an OpenAI-compatible LLM API.

Map  : summarise each chunk / result independently (parallel-friendly).
Reduce: combine the chunk summaries into one coherent final summary.
"""
from __future__ import annotations
import logging
from typing import List

import openai
import config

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


# ── Map step ───────────────────────────────────────────────────────────────
def summarise_chunk(text: str, context: str = "") -> str:
    """Summarise a single chunk of text (map step)."""
    if not text.strip():
        return ""
    ctx_line = f"\nContext / topic: {context}\n" if context else ""
    prompt = (
        f"{ctx_line}"
        f"Summarise the key information from the following text concisely "
        f"(3-5 sentences).  Extract facts, data, and insights only.\n\n"
        f"TEXT:\n{text[:3000]}"
    )
    try:
        resp = _get_client().chat.completions.create(
            model=config.SUMMARIZER_MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("Chunk summarisation failed: %s", exc)
        return text[:500]  # fallback: truncate


# ── Reduce step ────────────────────────────────────────────────────────────
def combine_summaries(summaries: List[str], topic: str) -> str:
    """Combine multiple chunk summaries into one coherent summary (reduce step)."""
    if not summaries:
        return "No content to summarise."
    joined = "\n\n---\n\n".join(s for s in summaries if s)
    prompt = (
        f"You are synthesising multiple research notes on the topic: '{topic}'.\n"
        f"Below are summaries from different sources.  Combine them into a single, "
        f"coherent, well-structured summary (up to 400 words).  Avoid repetition, "
        f"highlight the most important insights, and note any conflicting information.\n\n"
        f"SUMMARIES:\n{joined[:6000]}"
    )
    try:
        resp = _get_client().chat.completions.create(
            model=config.SUMMARIZER_MODEL,
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("Combine summaries failed: %s", exc)
        return joined[:800]


# ── Public helper ──────────────────────────────────────────────────────────
def map_reduce_summarise(texts: List[str], topic: str) -> str:
    """
    Full map-reduce pipeline:
      1. Summarise each text independently.
      2. Combine all summaries into a final coherent summary.
    """
    chunk_summaries = [summarise_chunk(t, context=topic) for t in texts if t.strip()]
    return combine_summaries(chunk_summaries, topic)
