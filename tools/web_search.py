"""
tools/web_search.py
Web search tool.  Uses Tavily if an API key is present, otherwise falls back
to DuckDuckGo (no key required).
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from typing import List

import config

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str = "web"


# ── DuckDuckGo (free, no key) ──────────────────────────────────────────────
def _search_duckduckgo(query: str, max_results: int) -> List[SearchResult]:
    try:
        from duckduckgo_search import DDGS
        results: List[SearchResult] = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", ""),
                    snippet=r.get("body", ""),
                    source="duckduckgo",
                ))
        return results
    except Exception as exc:
        logger.warning("DuckDuckGo search failed: %s", exc)
        return []


# ── Tavily (1 000 free searches/month) ────────────────────────────────────
def _search_tavily(query: str, max_results: int) -> List[SearchResult]:
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        resp = client.search(query, max_results=max_results, search_depth="advanced")
        results: List[SearchResult] = []
        for r in resp.get("results", []):
            results.append(SearchResult(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("content", ""),
                source="tavily",
            ))
        return results
    except Exception as exc:
        logger.warning("Tavily search failed: %s", exc)
        return []


# ── Public interface ───────────────────────────────────────────────────────
def web_search(query: str, max_results: int | None = None) -> List[SearchResult]:
    """
    Search the web for `query`.
    Prefers Tavily when TAVILY_API_KEY is set, otherwise uses DuckDuckGo.
    Returns a list of SearchResult objects (title / url / snippet).
    """
    n = max_results or config.MAX_SEARCH_RESULTS
    logger.info("Web search: %r  (max=%d)", query, n)

    if config.TAVILY_API_KEY:
        results = _search_tavily(query, n)
        if results:
            return results
        logger.info("Tavily returned nothing – falling back to DuckDuckGo")

    results = _search_duckduckgo(query, n)
    if not results:
        logger.warning("Both search providers returned nothing for: %r", query)
    return results


def format_results(results: List[SearchResult]) -> str:
    """Convert a list of SearchResult objects to a readable text block."""
    if not results:
        return "No search results found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r.title}")
        lines.append(f"    URL: {r.url}")
        lines.append(f"    {r.snippet[:400]}")
        lines.append("")
    return "\n".join(lines)
