"""
app.py
Streamlit web interface for the Autonomous Research Agent.

Run:
    streamlit run app.py
"""
from __future__ import annotations
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Autonomous Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inline CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stButton>button { width: 100%; border-radius: 8px; font-weight: 600; }
.task-card { background: var(--secondary-background-color); color: var(--text-color); border-radius: 8px; padding: 12px 16px;
             margin: 6px 0; border-left: 4px solid #ddd; }
.task-done { border-left-color: #28a745; }
.task-failed { border-left-color: #dc3545; }
.task-running { border-left-color: #ffc107; }
.task-pending { border-left-color: #6c757d; }
.metric-card { text-align: center; padding: 1rem; background: var(--secondary-background-color); color: var(--text-color);
               border-radius: 8px; border: 1px solid #e0e0e0; }
</style>
""", unsafe_allow_html=True)


# ── Session state helpers ─────────────────────────────────────────────────
def _init_state():
    defaults = {
        "running": False,
        "final_state": None,
        "log_messages": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Research Agent")
    st.markdown("Powered by **LangGraph + Open-Source LLMs**")
    st.divider()

    st.subheader("⚙️ Settings")
    api_key = st.text_input(
        "LLM API Key",
        type="password",
        value=os.getenv("LLM_API_KEY", ""),
        help="Optional if using local Ollama",
    )
    if api_key:
        os.environ["LLM_API_KEY"] = api_key

    base_url = st.text_input(
        "LLM Base URL",
        value=os.getenv("LLM_BASE_URL", ""),
        help="e.g. https://api.groq.com/openai/v1 or http://localhost:11434/v1",
    )
    if base_url:
        os.environ["LLM_BASE_URL"] = base_url

    tavily_key = st.text_input(
        "Tavily API Key (optional)",
        type="password",
        value=os.getenv("TAVILY_API_KEY", ""),
        help="Falls back to DuckDuckGo if not provided",
    )
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key

    st.divider()
    st.subheader("📚 Upload Documents (optional)")
    uploaded_files = st.file_uploader(
        "PDF / TXT / Markdown",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="These documents will be indexed and used in research",
    )

    st.divider()
    st.subheader("🔧 Advanced")
    max_tasks = st.slider("Max tasks in plan", 3, 10, 6)
    max_results = st.slider("Max search results / task", 3, 10, 5)

    # Write to env so config picks up overrides
    os.environ["MAX_TASKS_PER_PLAN"] = str(max_tasks)
    os.environ["MAX_SEARCH_RESULTS"] = str(max_results)

    st.divider()
    st.caption("All free tools used by default.\nTavily gives better search quality.")


# ── Main area ──────────────────────────────────────────────────────────────
st.title("🔬 Autonomous Research Agent")
st.markdown(
    "Enter a research question. The agent will plan sub-tasks, "
    "search the web, retrieve documents, and generate a full report."
)

query = st.text_area(
    "Research Query",
    placeholder="e.g. What are the latest breakthroughs in solid-state batteries?",
    height=80,
)

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    run_btn = st.button(
        "🚀 Start Research",
        disabled=not query.strip(),
        type="primary",
    )
with col2:
    if st.button("🗑️ Clear Results"):
        st.session_state.final_state = None
        st.session_state.log_messages = []
        st.rerun()
with col3:
    if st.session_state.final_state:
        report = st.session_state.final_state.get("final_report", "")
        st.download_button(
            "⬇️ Download Report",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
        )

if not os.getenv("LLM_API_KEY") and not os.getenv("LLM_BASE_URL"):
    st.warning("⚠️ Please enter an LLM API Key or LLM Base URL in the sidebar to begin.")

# ── Run pipeline ───────────────────────────────────────────────────────────
if run_btn and query.strip():
    st.session_state.running = True
    st.session_state.final_state = None
    st.session_state.log_messages = []

    # Save uploaded files to temp dir
    tmp_paths: List[str] = []
    if uploaded_files:
        tmp_dir = tempfile.mkdtemp()
        for uf in uploaded_files:
            tmp_path = Path(tmp_dir) / uf.name
            tmp_path.write_bytes(uf.getvalue())
            tmp_paths.append(str(tmp_path))

    progress_container = st.container()
    status_placeholder = progress_container.empty()
    plan_placeholder = progress_container.empty()
    log_placeholder = progress_container.empty()

    with st.spinner("Research in progress…"):
        try:
            import importlib
            import config as cfg
            importlib.reload(cfg)  # Pick up env changes

            cfg.validate()

            # Ingest documents
            if tmp_paths:
                status_placeholder.info(f"📄 Indexing {len(tmp_paths)} document(s)…")
                from tools.doc_loader import load_document
                from memory.vector_store import add_chunks
                for p in tmp_paths:
                    chunks = load_document(p)
                    if chunks:
                        add_chunks(chunks, collection_name="documents")

            # Run research
            status_placeholder.info("🧠 Planner is building a task plan…")

            from agents.graph import run_research
            final_state = run_research(query, uploaded_docs=tmp_paths)

            st.session_state.final_state = final_state
            st.session_state.running = False
            status_placeholder.success("✅ Research complete!")

        except Exception as exc:
            st.session_state.running = False
            st.error(f"❌ Error: {exc}")
            st.exception(exc)

    if st.session_state.final_state:
        st.rerun()

# ── Results display ────────────────────────────────────────────────────────
if st.session_state.final_state:
    state = st.session_state.final_state
    plan = state.get("plan", [])
    results = state.get("task_results", [])
    report = state.get("final_report", "")
    errors = state.get("errors", [])

    # ── Metrics row ────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tasks Planned", len(plan))
    m2.metric("Tasks Completed", sum(1 for t in plan if t.get("status") == "done"))
    m3.metric("Sources Found", sum(len(r.get("sources", [])) for r in results))
    m4.metric("Errors", len(errors))

    st.divider()

    # ── Tabs: Report | Plan | Sources | Raw ───────────────────────────────
    tab_report, tab_plan, tab_sources, tab_raw = st.tabs(
        ["📄 Report", "📋 Task Plan", "🔗 Sources", "🗃️ Raw Results"]
    )

    with tab_report:
        if report:
            st.markdown(report)
        else:
            st.info("Report not yet generated.")

    with tab_plan:
        st.subheader("Executed Research Plan")
        for i, task in enumerate(plan, 1):
            status = task.get("status", "pending")
            card_class = f"task-{status}"
            icon = {"done": "✅", "failed": "❌", "running": "⏳", "pending": "⬜"}.get(status, "❓")
            st.markdown(
                f'<div class="task-card {card_class}">'
                f'<strong>{icon} [{task["type"]}] Task {i}: {task["description"]}</strong><br>'
                f'<small>Query: <em>{task["query"]}</em></small>'
                f"</div>",
                unsafe_allow_html=True,
            )

    with tab_sources:
        st.subheader("All Sources Consulted")
        all_sources = []
        for r in results:
            for src in r.get("sources", []):
                if src not in all_sources:
                    all_sources.append(src)
        if all_sources:
            for i, src in enumerate(all_sources, 1):
                if src.startswith("http"):
                    st.markdown(f"{i}. [{src}]({src})")
                else:
                    st.markdown(f"{i}. `{src}` (local document)")
        else:
            st.info("No external sources recorded.")

    with tab_raw:
        st.subheader("Raw Task Results")
        for r in results:
            with st.expander(f"[{r.get('task_type', '?')}] {r.get('task_description', 'Task')}"):
                st.markdown(f"**Query:** {r.get('query', '')}")
                st.markdown(f"**Status:** {r.get('status', 'unknown')}")
                st.markdown("**Summary:**")
                st.markdown(r.get("summary", "No summary"))
                if r.get("sources"):
                    st.markdown("**Sources:** " + ", ".join(r["sources"][:5]))

    if errors:
        with st.expander(f"⚠️ {len(errors)} error(s)"):
            for e in errors:
                st.markdown(f"• {e}")
