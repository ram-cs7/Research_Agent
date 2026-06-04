"""
tests/test_tools.py
Unit tests for tool layer — no API calls, no disk I/O (mocked).
"""
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("LLM_API_KEY", "test-key")

# ── Stub heavy optional dependencies before importing our modules ───────────
for mod_name in ["chromadb", "sentence_transformers", "PyPDF2", "weasyprint"]:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)


# ════════════════════════════════════════════════════════════════════════════
class TestDocChunking(unittest.TestCase):
    """Test text chunking logic in doc_loader."""

    def setUp(self):
        from tools.doc_loader import _chunk_text
        self.chunk_text = _chunk_text

    def test_short_text_single_chunk(self):
        chunks = self.chunk_text("hello world", "test.txt", chunk_size=500, overlap=50)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "hello world")
        self.assertEqual(chunks[0].source, "test.txt")

    def test_long_text_multiple_chunks(self):
        words = " ".join([f"word{i}" for i in range(600)])
        chunks = self.chunk_text(words, "test.txt", chunk_size=100, overlap=10)
        self.assertGreater(len(chunks), 1)

    def test_chunk_overlap(self):
        words = " ".join([f"w{i}" for i in range(200)])
        chunks = self.chunk_text(words, "src", chunk_size=100, overlap=20)
        # With overlap, chunks should share some words at boundaries
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertEqual(chunks[1].chunk_index, 1)

    def test_empty_text(self):
        chunks = self.chunk_text("", "empty.txt")
        self.assertEqual(len(chunks), 0)

    def test_chunk_metadata(self):
        chunks = self.chunk_text("some text content here", "my_doc.pdf", page=3)
        self.assertEqual(chunks[0].page, 3)
        self.assertEqual(chunks[0].source, "my_doc.pdf")


# ════════════════════════════════════════════════════════════════════════════
class TestWebSearchResult(unittest.TestCase):
    """Test SearchResult dataclass and format_results."""

    def setUp(self):
        from tools.web_search import SearchResult, format_results
        self.SearchResult = SearchResult
        self.format_results = format_results

    def test_format_empty(self):
        output = self.format_results([])
        self.assertIn("No search results", output)

    def test_format_single_result(self):
        r = self.SearchResult(
            title="Test Title",
            url="https://example.com",
            snippet="This is a test snippet.",
        )
        output = self.format_results([r])
        self.assertIn("Test Title", output)
        self.assertIn("https://example.com", output)
        self.assertIn("test snippet", output)

    def test_format_multiple_results(self):
        results = [
            self.SearchResult(f"Title {i}", f"https://example.com/{i}", f"Snippet {i}")
            for i in range(3)
        ]
        output = self.format_results(results)
        self.assertIn("[1]", output)
        self.assertIn("[2]", output)
        self.assertIn("[3]", output)

    def test_snippet_truncated_at_400_chars(self):
        long_snippet = "x" * 600
        r = self.SearchResult("T", "https://u.com", long_snippet)
        output = self.format_results([r])
        # Snippet should not appear full length in output
        self.assertNotIn("x" * 500, output)


# ════════════════════════════════════════════════════════════════════════════
class TestDuckDuckGoSearch(unittest.TestCase):
    """Test DuckDuckGo search wrapper (mocked)."""

    def test_duckduckgo_returns_results(self):
        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__ = MagicMock(return_value=mock_ddgs_instance)
        mock_ddgs_instance.__exit__ = MagicMock(return_value=False)
        mock_ddgs_instance.text.return_value = [
            {"title": "AI News", "href": "https://ai.example.com", "body": "AI is advancing fast."},
            {"title": "ML Trends", "href": "https://ml.example.com", "body": "ML is widely adopted."},
        ]
        with patch("duckduckgo_search.DDGS", return_value=mock_ddgs_instance):
            from tools.web_search import _search_duckduckgo
            results = _search_duckduckgo("AI trends", max_results=5)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].title, "AI News")
        self.assertEqual(results[0].source, "duckduckgo")

    def test_duckduckgo_failure_returns_empty(self):
        with patch("duckduckgo_search.DDGS", side_effect=Exception("network error")):
            from tools.web_search import _search_duckduckgo
            results = _search_duckduckgo("anything", max_results=3)
        self.assertEqual(results, [])


# ════════════════════════════════════════════════════════════════════════════
class TestSummarizer(unittest.TestCase):
    """Test summarizer functions (LLM API mocked)."""

    def _mock_llm_response(self, text: str):
        mock_resp = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = text
        mock_resp.choices = [mock_choice]
        return mock_resp

    @patch("tools.summarizer._get_client")
    def test_summarise_chunk(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = self._mock_llm_response("Short summary.")
        mock_get_client.return_value = client
        from tools.summarizer import summarise_chunk
        result = summarise_chunk("Long text about AI and machine learning " * 50, context="AI")
        self.assertIn("summary", result.lower())

    @patch("tools.summarizer._get_client")
    def test_combine_summaries(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = self._mock_llm_response("Combined insight.")
        mock_get_client.return_value = client
        from tools.summarizer import combine_summaries
        result = combine_summaries(["Summary A", "Summary B", "Summary C"], topic="test")
        self.assertIn("insight", result.lower())

    @patch("tools.summarizer._get_client")
    def test_empty_text_returns_empty(self, mock_get_client):
        from tools.summarizer import summarise_chunk
        result = summarise_chunk("   ", context="test")
        self.assertEqual(result, "")

    @patch("tools.summarizer._get_client")
    def test_combine_empty_list(self, mock_get_client):
        from tools.summarizer import combine_summaries
        result = combine_summaries([], topic="test")
        self.assertIn("No content", result)

    @patch("tools.summarizer._get_client")
    def test_map_reduce_pipeline(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = self._mock_llm_response("Final synthesis.")
        mock_get_client.return_value = client
        from tools.summarizer import map_reduce_summarise
        result = map_reduce_summarise(
            ["Text about quantum computing.", "More text about qubits."],
            topic="Quantum computing"
        )
        self.assertTrue(len(result) > 0)


# ════════════════════════════════════════════════════════════════════════════
class TestURLLoader(unittest.TestCase):
    """Test URL-based document loading (HTTP mocked)."""

    def test_load_url_extracts_text(self):
        import requests as req_mod
        mock_resp = MagicMock()
        mock_resp.text = "<html><body><p>Hello world. This is test content.</p></body></html>"
        mock_resp.raise_for_status = MagicMock()
        with patch.object(req_mod, "get", return_value=mock_resp):
            from tools.doc_loader import load_url
            chunks = load_url("https://example.com")
        self.assertGreater(len(chunks), 0)
        self.assertIn("example.com", chunks[0].source)

    def test_load_url_failure_returns_empty(self):
        import requests as req_mod
        with patch.object(req_mod, "get", side_effect=Exception("connection error")):
            from tools.doc_loader import load_url
            chunks = load_url("https://bad-url.example.com")
        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
