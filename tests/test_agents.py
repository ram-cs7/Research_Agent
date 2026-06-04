"""
tests/test_agents.py
Unit tests for the Planner and Executor agent nodes.
All LLM API calls and tool calls are mocked.
"""
import os
import sys
import json
import types
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("LLM_API_KEY", "test-key")

# Stub heavy optional libs
for mod_name in ["chromadb", "sentence_transformers", "PyPDF2", "weasyprint"]:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)


# ════════════════════════════════════════════════════════════════════════════
class TestPlanner(unittest.TestCase):
    """Test planner_node task decomposition."""

    def _make_llm_resp(self, content: str):
        mock_resp = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = content
        mock_resp.choices = [mock_choice]
        return mock_resp

    def _base_state(self, query="AI in healthcare", docs=None):
        return {
            "query": query,
            "uploaded_docs": docs or [],
            "plan": [], "current_task_index": 0,
            "task_results": [], "memory_context": [],
            "section_summaries": [], "final_report": "",
            "status": "planning", "errors": [], "run_id": "",
        }

    @patch("agents.planner._get_client")
    def test_planner_returns_tasks(self, mock_get_client):
        plan_json = json.dumps([
            {"type": "web_search", "description": "Overview", "query": "AI in healthcare 2025"},
            {"type": "web_search", "description": "Applications", "query": "AI diagnostics tools"},
            {"type": "analyze", "description": "Synthesise", "query": "Synthesise AI healthcare findings"},
        ])
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_llm_resp(plan_json)
        mock_get_client.return_value = client

        from agents.planner import planner_node
        result = planner_node(self._base_state())

        plan = result["plan"]
        self.assertEqual(len(plan), 3)
        self.assertEqual(plan[0]["type"], "web_search")
        self.assertEqual(plan[2]["type"], "analyze")
        self.assertEqual(result["status"], "executing")
        self.assertEqual(result["current_task_index"], 0)

    @patch("agents.planner._get_client")
    def test_planner_sets_task_ids(self, mock_get_client):
        plan_json = json.dumps([
            {"type": "web_search", "description": "Task A", "query": "query A"},
        ])
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_llm_resp(plan_json)
        mock_get_client.return_value = client

        from agents.planner import planner_node
        result = planner_node(self._base_state())
        self.assertEqual(result["plan"][0]["id"], "task_1")
        self.assertEqual(result["plan"][0]["status"], "pending")

    @patch("agents.planner._get_client")
    def test_planner_strips_doc_retrieval_without_docs(self, mock_get_client):
        plan_json = json.dumps([
            {"type": "web_search", "description": "Search", "query": "test"},
            {"type": "doc_retrieval", "description": "Retrieve docs", "query": "from docs"},
        ])
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_llm_resp(plan_json)
        mock_get_client.return_value = client

        from agents.planner import planner_node
        result = planner_node(self._base_state(docs=[]))  # no docs uploaded
        types_ = [t["type"] for t in result["plan"]]
        self.assertNotIn("doc_retrieval", types_)

    @patch("agents.planner._get_client")
    def test_planner_allows_doc_retrieval_with_docs(self, mock_get_client):
        plan_json = json.dumps([
            {"type": "doc_retrieval", "description": "From uploaded", "query": "key findings"},
        ])
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_llm_resp(plan_json)
        mock_get_client.return_value = client

        from agents.planner import planner_node
        result = planner_node(self._base_state(docs=["paper.pdf"]))
        self.assertEqual(result["plan"][0]["type"], "doc_retrieval")

    @patch("agents.planner._get_client")
    def test_planner_falls_back_on_bad_json(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.return_value = self._make_llm_resp("This is not JSON at all.")
        mock_get_client.return_value = client

        from agents.planner import planner_node
        # Should NOT raise — should return fallback minimal plan
        result = planner_node(self._base_state())
        self.assertGreater(len(result["plan"]), 0)

    @patch("agents.planner._get_client")
    def test_planner_handles_api_failure(self, mock_get_client):
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("API error")
        mock_get_client.return_value = client

        from agents.planner import planner_node
        result = planner_node(self._base_state())
        # Fallback plan should still have at least 1 task
        self.assertGreater(len(result["plan"]), 0)


# ════════════════════════════════════════════════════════════════════════════
class TestParsePlan(unittest.TestCase):
    """Unit tests for _parse_plan helper."""

    def setUp(self):
        from agents.planner import _parse_plan
        self.parse = _parse_plan

    def test_valid_json_array(self):
        raw = json.dumps([
            {"type": "web_search", "description": "A", "query": "q1"},
            {"type": "analyze", "description": "B", "query": "q2"},
        ])
        tasks = self.parse(raw, has_docs=False)
        self.assertEqual(len(tasks), 2)

    def test_strips_markdown_fences(self):
        raw = "```json\n" + json.dumps([{"type": "web_search", "description": "A", "query": "q"}]) + "\n```"
        tasks = self.parse(raw, has_docs=False)
        self.assertEqual(len(tasks), 1)

    def test_invalid_json_raises(self):
        with self.assertRaises((ValueError, Exception)):
            self.parse("completely invalid text", has_docs=False)

    def test_respects_max_tasks(self):
        import config
        many = [{"type": "web_search", "description": f"T{i}", "query": f"q{i}"}
                for i in range(20)]
        tasks = self.parse(json.dumps(many), has_docs=False)
        self.assertLessEqual(len(tasks), config.MAX_TASKS_PER_PLAN)


# ════════════════════════════════════════════════════════════════════════════
class TestExecutor(unittest.TestCase):
    """Test executor_node with mocked tools."""

    def _state(self, tasks, idx=0, results=None):
        from agents.state import Task
        return {
            "query": "test query",
            "uploaded_docs": [],
            "plan": tasks,
            "current_task_index": idx,
            "task_results": results or [],
            "memory_context": [],
            "section_summaries": [],
            "final_report": "",
            "status": "executing",
            "errors": [],
            "run_id": "test_run",
        }

    def _task(self, task_id, task_type, desc, query, status="pending"):
        return {
            "id": task_id, "type": task_type, "description": desc,
            "query": query, "status": status, "result": None, "sources": [],
        }

    def test_executor_runs_web_search_task(self):
        import agents.executor as exe_mod
        mock_mem = MagicMock()
        mock_mem.format_context.return_value = ""
        fake_result = {"raw": "Raw output", "summary": "Summarised AI findings", "sources": ["https://example.com"]}
        with patch.object(exe_mod, "_get_memory", return_value=mock_mem), \
             patch.object(exe_mod, "_run_web_search", return_value=fake_result):
            tasks = [self._task("task_1", "web_search", "AI overview", "AI 2025")]
            result = exe_mod.executor_node(self._state(tasks, idx=0))
        self.assertEqual(result["current_task_index"], 1)
        self.assertEqual(len(result["task_results"]), 1)
        self.assertEqual(result["task_results"][0]["task_type"], "web_search")
        self.assertEqual(result["task_results"][0]["status"], "done")

    def test_executor_advances_index(self):
        import agents.executor as exe_mod
        mock_mem = MagicMock()
        mock_mem.format_context.return_value = ""
        fake_result = {"raw": "", "summary": "ok", "sources": []}
        with patch.object(exe_mod, "_get_memory", return_value=mock_mem), \
             patch.object(exe_mod, "_run_web_search", return_value=fake_result):
            tasks = [
                self._task("task_1", "web_search", "Task 1", "q1"),
                self._task("task_2", "web_search", "Task 2", "q2"),
            ]
            result = exe_mod.executor_node(self._state(tasks, idx=0))
        self.assertEqual(result["current_task_index"], 1)
        self.assertEqual(result["status"], "executing")

    def test_executor_marks_done_on_last_task(self):
        import agents.executor as exe_mod
        mock_mem = MagicMock()
        mock_mem.format_context.return_value = ""
        fake_result = {"raw": "", "summary": "done", "sources": []}
        with patch.object(exe_mod, "_get_memory", return_value=mock_mem), \
             patch.object(exe_mod, "_run_web_search", return_value=fake_result):
            tasks = [self._task("task_1", "web_search", "Only task", "query")]
            result = exe_mod.executor_node(self._state(tasks, idx=0))
        self.assertEqual(result["status"], "summarising")

    def test_executor_handles_tool_failure_gracefully(self):
        import agents.executor as exe_mod
        mock_mem = MagicMock()
        mock_mem.format_context.return_value = ""
        with patch.object(exe_mod, "_get_memory", return_value=mock_mem), \
             patch.object(exe_mod, "_run_web_search", side_effect=Exception("Tool crashed")):
            tasks = [self._task("task_1", "web_search", "Failing task", "query")]
            result = exe_mod.executor_node(self._state(tasks, idx=0))
        self.assertEqual(result["task_results"][0]["status"], "failed")
        self.assertEqual(len(result["errors"]), 1)

    def test_executor_past_end_transitions_to_summarising(self):
        import agents.executor as exe_mod
        tasks = [self._task("task_1", "web_search", "Done task", "q", status="done")]
        result = exe_mod.executor_node(self._state(tasks, idx=1))
        self.assertEqual(result["status"], "summarising")


# ════════════════════════════════════════════════════════════════════════════
class TestGraph(unittest.TestCase):
    """Test graph construction (no execution)."""

    def test_graph_compiles(self):
        from agents.graph import build_graph
        graph = build_graph()
        self.assertIsNotNone(graph)

    def test_graph_has_correct_nodes(self):
        from agents.graph import build_graph
        graph = build_graph()
        # LangGraph compiled graph exposes get_graph()
        g = graph.get_graph()
        node_ids = list(g.nodes.keys())
        for required in ["planner", "executor", "summariser", "reporter"]:
            self.assertIn(required, node_ids, f"Missing node: {required}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
