"""
report/generator.py
Reporter node – generates the final structured Markdown report using Jinja2
and optionally exports it to PDF via WeasyPrint (optional dependency).
"""
from __future__ import annotations
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import openai
from jinja2 import Environment, FileSystemLoader, select_autoescape

import config
from agents.state import ResearchState

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
_jinja_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape([]),
)

_client: openai.OpenAI | None = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(
            api_key=config.LLM_API_KEY or "ollama",
            base_url=config.LLM_BASE_URL if config.LLM_BASE_URL else None
        )
    return _client


# ── Conclusion generation ──────────────────────────────────────────────────
def _generate_conclusion(query: str, section_summaries: List[Dict]) -> str:
    combined = "\n".join(s.get("content", "") for s in section_summaries)
    prompt = (
        f"Based on the following research findings about '{query}', write a concise "
        f"conclusion (3-5 sentences) that summarises the key takeaways and any "
        f"remaining open questions.\n\nFindings:\n{combined[:4000]}"
    )
    try:
        resp = _get_client().chat.completions.create(
            model=config.REPORTER_MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("Conclusion generation failed: %s", exc)
        return "Research complete. See findings above for details."


def _generate_executive_summary(query: str, section_summaries: List[Dict]) -> str:
    combined = "\n".join(
        f"Section: {s.get('title', '')}\n{s.get('content', '')}"
        for s in section_summaries
    )
    prompt = (
        f"Write a 100-150 word executive summary of a research report on '{query}'. "
        f"Be direct, factual, and highlight the 2-3 most important findings.\n\n"
        f"Sections:\n{combined[:4000]}"
    )
    try:
        resp = _get_client().chat.completions.create(
            model=config.REPORTER_MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("Executive summary generation failed: %s", exc)
        return section_summaries[0]["content"][:300] if section_summaries else ""


# ── Markdown render ────────────────────────────────────────────────────────
def render_markdown_report(state: ResearchState) -> str:
    query = state["query"]
    plan = state.get("plan", [])
    sections = state.get("section_summaries", [])
    errors = state.get("errors", [])
    run_id = state.get("run_id", "unknown")

    # Separate synthesis section from normal sections
    normal_sections = [s for s in sections if s.get("title") != "Synthesis & Analysis"]
    synthesis = next((s for s in sections if s.get("title") == "Synthesis & Analysis"), None)

    exec_summary = _generate_executive_summary(query, normal_sections or sections)
    conclusion = _generate_conclusion(query, sections)

    report_title = f"Research Report: {query[:80]}"
    date_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    template = _jinja_env.get_template("report_template.md")
    return template.render(
        title=report_title,
        date=date_str,
        query=query,
        run_id=run_id,
        executive_summary=exec_summary,
        sections=normal_sections if normal_sections else sections,
        conclusion=conclusion,
        plan=plan,
        errors=errors,
    )


# ── Save to disk ───────────────────────────────────────────────────────────
def save_report(report_text: str, run_id: str, fmt: str = "md") -> Path:
    """Save the report string to disk and return the path."""
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{run_id}_{timestamp}.{fmt}"
    out_path = config.REPORTS_DIR / filename

    if fmt == "md":
        out_path.write_text(report_text, encoding="utf-8")
    elif fmt == "html":
        try:
            import markdown as md_lib
            html_body = md_lib.markdown(report_text, extensions=["tables"])
            html = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<title>Research Report</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 860px; margin: 40px auto;
         padding: 0 20px; line-height: 1.7; color: #222; }}
  h1 {{ font-size: 1.8rem; border-bottom: 2px solid #333; padding-bottom: 8px; }}
  h2 {{ font-size: 1.3rem; margin-top: 2rem; color: #333; }}
  h3 {{ color: #555; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
  th {{ background: #f5f5f5; }}
  a {{ color: #0066cc; }}
  hr {{ border: none; border-top: 1px solid #ddd; }}
</style>
</head><body>{html_body}</body></html>"""
            out_path.write_text(html, encoding="utf-8")
        except ImportError:
            out_path.write_text(report_text, encoding="utf-8")
    elif fmt == "pdf":
        try:
            import markdown as md_lib
            from weasyprint import HTML as WP_HTML
            html_body = md_lib.markdown(report_text, extensions=["tables"])
            WP_HTML(string=f"<html><body>{html_body}</body></html>").write_pdf(str(out_path))
        except ImportError:
            # fallback to md
            out_path = out_path.with_suffix(".md")
            out_path.write_text(report_text, encoding="utf-8")

    logger.info("Report saved: %s", out_path)
    return out_path


# ── LangGraph node ─────────────────────────────────────────────────────────
def reporter_node(state: ResearchState) -> Dict[str, Any]:
    """Final node – render and save the Markdown report."""
    logger.info("Reporter: generating final report")
    report_text = render_markdown_report(state)
    run_id = state.get("run_id", "unknown")
    out_path = save_report(report_text, run_id, fmt="md")
    # Also save HTML version
    save_report(report_text, run_id, fmt="html")
    logger.info("Reporter: done — %s", out_path)
    return {
        "final_report": report_text,
        "status": "done",
    }
