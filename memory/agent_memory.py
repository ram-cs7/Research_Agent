"""
memory/agent_memory.py
Lightweight agent memory layer built on top of vector_store.
The agent adds "memories" (key facts / observations) during a run and
can retrieve the most relevant ones before each tool call.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from memory.vector_store import add_chunks, query_similar, collection_count
from tools.doc_loader import DocChunk

logger = logging.getLogger(__name__)

MEMORY_COLLECTION = "agent_memory"


@dataclass
class Memory:
    content: str
    source: str = "agent"
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    run_id: str = ""


class AgentMemory:
    """
    Per-session agent memory.
    Stores facts as vector embeddings and retrieves contextually relevant ones.
    """

    def __init__(self, run_id: str = "default"):
        self.run_id = run_id
        self._memories: List[Memory] = []

    # ── Write ──────────────────────────────────────────────────────────────
    def add(self, content: str, source: str = "agent") -> None:
        """Persist a memory string to the vector store."""
        if not content.strip():
            return
        mem = Memory(content=content, source=source, run_id=self.run_id)
        self._memories.append(mem)
        chunk = DocChunk(
            text=content,
            source=f"memory:{source}",
            page=0,
            chunk_index=len(self._memories),
            metadata={"run_id": self.run_id, "timestamp": mem.timestamp},
        )
        add_chunks([chunk], collection_name=MEMORY_COLLECTION)
        logger.debug("Memory added: %s…", content[:60])

    def add_task_result(self, task_id: str, task_description: str, result: str) -> None:
        """Convenience method to add a completed task result to memory."""
        content = f"Task '{task_description}' result:\n{result[:800]}"
        self.add(content, source=f"task:{task_id}")

    # ── Read ───────────────────────────────────────────────────────────────
    def query(self, query_text: str, n: int = 4) -> List[str]:
        """Return the n most relevant memory snippets for `query_text`."""
        if collection_count(MEMORY_COLLECTION) == 0:
            return []
        results = query_similar(query_text, collection_name=MEMORY_COLLECTION, n_results=n)
        return [r["text"] for r in results]

    def format_context(self, query_text: str, n: int = 4) -> str:
        """Return a formatted memory context block ready to inject into a prompt."""
        snippets = self.query(query_text, n=n)
        if not snippets:
            return ""
        parts = [f"- {s[:300]}" for s in snippets]
        return "Relevant memory from earlier in this research run:\n" + "\n".join(parts)

    # ── Metadata ───────────────────────────────────────────────────────────
    @property
    def memory_count(self) -> int:
        return len(self._memories)

    def __repr__(self) -> str:
        return f"<AgentMemory run_id={self.run_id!r} memories={self.memory_count}>"
