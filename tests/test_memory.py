"""
tests/test_memory.py
Unit tests for AgentMemory and vector store helpers.
ChromaDB is mocked to avoid disk I/O during testing.
"""
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("LLM_API_KEY", "test-key")

# ── Stub chromadb and sentence_transformers ────────────────────────────────
chroma_stub = types.ModuleType("chromadb")
chroma_config_stub = types.ModuleType("chromadb.config")
chroma_stub.config = chroma_config_stub

class _FakeCollection:
    def __init__(self):
        self._docs = []
        self._ids = []

    def add(self, ids, embeddings, documents, metadatas):
        self._docs.extend(documents)
        self._ids.extend(ids)

    def query(self, query_embeddings, n_results, include):
        n = min(n_results, len(self._docs))
        return {
            "documents": [self._docs[:n]],
            "metadatas": [[{"source": "test", "page": 0} for _ in range(n)]],
            "distances": [[0.1 * i for i in range(n)]],
        }

    def count(self):
        return len(self._docs)

class _FakeChromaClient:
    def __init__(self, *args, **kwargs):
        self._collections = {}
    def get_or_create_collection(self, name, metadata=None):
        if name not in self._collections:
            self._collections[name] = _FakeCollection()
        return self._collections[name]
    def delete_collection(self, name):
        self._collections.pop(name, None)

chroma_stub.PersistentClient = _FakeChromaClient
sys.modules["chromadb"] = chroma_stub
sys.modules["chromadb.config"] = chroma_config_stub

st_stub = types.ModuleType("sentence_transformers")
class _FakeST:
    def __init__(self, model_name=None):
        pass
    def encode(self, texts, show_progress_bar=False):
        import numpy as np
        return np.zeros((len(texts), 384))
st_stub.SentenceTransformer = _FakeST
sys.modules["sentence_transformers"] = st_stub

# Also stub weasyprint + PyPDF2
for mod in ["weasyprint", "PyPDF2"]:
    sys.modules[mod] = types.ModuleType(mod)


# ════════════════════════════════════════════════════════════════════════════
class TestVectorStore(unittest.TestCase):
    """Test vector store operations with fake ChromaDB."""

    def setUp(self):
        # Reset singletons
        import memory.vector_store as vs
        vs._chroma_client = None
        vs._embedder = None
        self.vs = vs

    def _make_chunks(self, n=3):
        from tools.doc_loader import DocChunk
        return [
            DocChunk(text=f"Content about topic {i}", source=f"doc_{i}.txt", page=i)
            for i in range(n)
        ]

    def test_add_chunks_returns_count(self):
        chunks = self._make_chunks(5)
        added = self.vs.add_chunks(chunks, collection_name="test_col")
        self.assertEqual(added, 5)

    def test_add_empty_chunks(self):
        added = self.vs.add_chunks([], collection_name="test_col")
        self.assertEqual(added, 0)

    def test_query_similar_returns_results(self):
        chunks = self._make_chunks(5)
        self.vs.add_chunks(chunks, collection_name="query_col")
        results = self.vs.query_similar("topic", collection_name="query_col", n_results=3)
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 3)
        if results:
            self.assertIn("text", results[0])
            self.assertIn("source", results[0])
            self.assertIn("score", results[0])

    def test_query_empty_collection_returns_empty(self):
        results = self.vs.query_similar("query", collection_name="empty_col_xyz", n_results=5)
        self.assertEqual(results, [])

    def test_collection_count(self):
        chunks = self._make_chunks(4)
        self.vs.add_chunks(chunks, collection_name="count_col")
        count = self.vs.collection_count("count_col")
        self.assertEqual(count, 4)

    def test_scores_are_between_0_and_1(self):
        chunks = self._make_chunks(3)
        self.vs.add_chunks(chunks, collection_name="score_col")
        results = self.vs.query_similar("topic", collection_name="score_col", n_results=3)
        for r in results:
            self.assertGreaterEqual(r["score"], 0.0)
            self.assertLessEqual(r["score"], 1.0)


# ════════════════════════════════════════════════════════════════════════════
class TestAgentMemory(unittest.TestCase):
    """Test AgentMemory add / query / format_context."""

    def setUp(self):
        import memory.vector_store as vs
        vs._chroma_client = None
        vs._embedder = None
        from memory.agent_memory import AgentMemory
        self.memory = AgentMemory(run_id="test_run_001")

    def test_add_increments_count(self):
        self.memory.add("Quantum computers use qubits.")
        self.assertEqual(self.memory.memory_count, 1)
        self.memory.add("Photosynthesis converts sunlight.")
        self.assertEqual(self.memory.memory_count, 2)

    def test_add_empty_string_ignored(self):
        self.memory.add("")
        self.memory.add("   ")
        self.assertEqual(self.memory.memory_count, 0)

    def test_add_task_result(self):
        self.memory.add_task_result("task_1", "AI research", "Findings about neural networks.")
        self.assertEqual(self.memory.memory_count, 1)

    def test_query_returns_list(self):
        self.memory.add("Neural networks mimic the brain.")
        self.memory.add("LLMs are large language models.")
        results = self.memory.query("artificial intelligence", n=2)
        self.assertIsInstance(results, list)

    def test_format_context_empty_memory(self):
        fresh = __import__("memory.agent_memory", fromlist=["AgentMemory"]).AgentMemory("empty_run")
        ctx = fresh.format_context("anything", n=3)
        self.assertEqual(ctx, "")

    def test_format_context_prefix(self):
        self.memory.add("Key finding: AI is transforming healthcare.")
        ctx = self.memory.format_context("AI healthcare", n=2)
        if ctx:  # Only check format if memory was retrieved
            self.assertIn("Relevant memory", ctx)

    def test_repr(self):
        r = repr(self.memory)
        self.assertIn("test_run_001", r)
        self.assertIn("memories=", r)


# ════════════════════════════════════════════════════════════════════════════
class TestReportGenerator(unittest.TestCase):
    """Test report rendering with a mock state."""

    def _mock_state(self):
        return {
            "query": "The future of renewable energy",
            "plan": [
                {"id": "task_1", "type": "web_search", "description": "Overview", "status": "done", "query": "renewable energy 2025"},
                {"id": "task_2", "type": "analyze", "description": "Synthesise", "status": "done", "query": "synthesise"},
            ],
            "section_summaries": [
                {"title": "Solar Power Trends", "content": "Solar capacity grew by 50% in 2024.", "sources": ["https://energy.gov"]},
                {"title": "Wind Energy", "content": "Offshore wind is expanding rapidly.", "sources": []},
            ],
            "errors": [],
            "run_id": "rpt_test_001",
            "task_results": [],
            "final_report": "",
            "status": "reporting",
            "uploaded_docs": [],
            "memory_context": [],
            "current_task_index": 2,
        }

    @patch("report.generator._get_client")
    def test_render_returns_string(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Executive summary text."))]
        )
        mock_get_client.return_value = client

        from report.generator import render_markdown_report
        state = self._mock_state()
        report = render_markdown_report(state)
        self.assertIsInstance(report, str)

    @patch("report.generator._get_client")
    def test_render_contains_query(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Some summary."))]
        )
        mock_get_client.return_value = client

        from report.generator import render_markdown_report
        state = self._mock_state()
        report = render_markdown_report(state)
        self.assertIn("renewable energy", report)

    @patch("report.generator._get_client")
    def test_render_contains_section_titles(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Summary."))]
        )
        mock_get_client.return_value = client

        from report.generator import render_markdown_report
        state = self._mock_state()
        report = render_markdown_report(state)
        self.assertIn("Solar Power Trends", report)

    @patch("report.generator._get_client")
    def test_save_report_creates_file(self, mock_get_client):
        import tempfile
        from pathlib import Path
        import config

        client = MagicMock()
        client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="ok."))])
        mock_get_client.return_value = client

        original_reports_dir = config.REPORTS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            config.REPORTS_DIR = Path(tmp)
            from report.generator import save_report
            path = save_report("# Test Report\n\nContent here.", "test_001", fmt="md")
            self.assertTrue(path.exists())
            content = path.read_text()
            self.assertIn("Test Report", content)
        config.REPORTS_DIR = original_reports_dir


if __name__ == "__main__":
    unittest.main(verbosity=2)
