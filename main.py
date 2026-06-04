"""
main.py
CLI entry point for the Autonomous Research Agent.

Usage:
    python main.py "What are the latest developments in quantum computing?"
    python main.py "AI regulation in Europe" --docs paper.pdf report.txt
    python main.py --help
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

console = Console()


def ingest_documents(doc_paths: list[str]) -> list[str]:
    """Load and index documents into ChromaDB before the research run."""
    from tools.doc_loader import load_document
    from memory.vector_store import add_chunks, collection_count

    indexed_paths = []
    for path in doc_paths:
        console.print(f"  📄 Ingesting: [cyan]{path}[/cyan]")
        chunks = load_document(path)
        if chunks:
            add_chunks(chunks, collection_name="documents")
            indexed_paths.append(path)
            console.print(f"     → {len(chunks)} chunks indexed  (total: {collection_count('documents')})")
        else:
            console.print(f"     ⚠  No content extracted from {path}", style="yellow")
    return indexed_paths


def print_plan(plan: list) -> None:
    table = Table(title="Research Plan", show_header=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=4)
    table.add_column("Type", width=14)
    table.add_column("Task")
    table.add_column("Status", width=10)

    for i, task in enumerate(plan, 1):
        status_style = {
            "done": "green",
            "failed": "red",
            "running": "yellow",
        }.get(task.get("status", "pending"), "dim")
        table.add_row(
            str(i),
            task.get("type", ""),
            task.get("description", ""),
            f"[{status_style}]{task.get('status', 'pending')}[/{status_style}]",
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous Research Agent – powered by LangGraph + open-source LLMs"
    )
    parser.add_argument("query", help="Research question or topic")
    parser.add_argument(
        "--docs", nargs="*", default=[],
        help="Paths to PDF / TXT / Markdown files to include in research",
    )
    parser.add_argument(
        "--output", default=None,
        help="Path to save the final Markdown report (default: auto in ./data/reports/)",
    )
    args = parser.parse_args()

    console.print(Panel.fit(
        f"[bold white]🔬 Autonomous Research Agent[/bold white]\n"
        f"[dim]Query:[/dim] {args.query}",
        border_style="blue",
    ))
    console.print()

    # ── Validate config ────────────────────────────────────────────────────
    try:
        import config
        config.validate()
    except EnvironmentError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        sys.exit(1)

    # ── Ingest documents ───────────────────────────────────────────────────
    uploaded_docs: list[str] = []
    if args.docs:
        console.print("[bold]Step 1 – Ingesting documents[/bold]")
        uploaded_docs = ingest_documents(args.docs)
        console.print()

    # ── Run research pipeline ──────────────────────────────────────────────
    from agents.graph import run_research

    console.print("[bold]Step 2 – Running research pipeline[/bold]")
    start = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=False,
    ) as progress:
        task_id = progress.add_task("Planning research tasks…", total=None)

        final_state = run_research(args.query, uploaded_docs=uploaded_docs)

        progress.update(task_id, description="✅ Research complete!", completed=True)

    elapsed = time.time() - start
    console.print(f"\n⏱  Completed in [cyan]{elapsed:.1f}s[/cyan]\n")

    # ── Show plan results ──────────────────────────────────────────────────
    console.print("[bold]Research Plan – Results[/bold]")
    print_plan(final_state.get("plan", []))
    console.print()

    # ── Show errors if any ─────────────────────────────────────────────────
    errors = final_state.get("errors", [])
    if errors:
        console.print(f"[yellow]⚠  {len(errors)} error(s) during run:[/yellow]")
        for e in errors:
            console.print(f"  • {e}", style="dim")
        console.print()

    # ── Display report ─────────────────────────────────────────────────────
    report = final_state.get("final_report", "")
    if report:
        console.print("[bold]Final Report[/bold]")
        console.print(Markdown(report[:6000]))  # Truncate display; full report on disk
        if len(report) > 6000:
            console.print("[dim](report truncated for display – full version saved to disk)[/dim]")

    # ── Save custom output path ────────────────────────────────────────────
    if args.output and report:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        console.print(f"\n📄 Report also saved to: [cyan]{out}[/cyan]")

    console.print(f"\n✅ Done!  Reports in [cyan]{config.REPORTS_DIR}[/cyan]")


if __name__ == "__main__":
    main()
