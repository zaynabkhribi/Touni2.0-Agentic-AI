"""Smoke test of the Streamlit app with a fake agent system (no API key). Run: python tests/test_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from streamlit.testing.v1 import AppTest

import src.vectorstore as vs
vs.index_exists = lambda: True
vs.get_collection = lambda: type("C", (), {"count": lambda self: 42})()

import agent.runner as runner


class FakeSystem:
    def __init__(self, tool_names=(), *a, **k):
        pass

    def ask(self, question, thread_id=None):
        return {"answer": "Le Ribat coûte 5.0 TND [1], la médina est classée [2].", "status": "ok",
                "sources": [{"type": "sql", "ref": 1, "sql": "SELECT 1", "rows": [[5.0]]},
                            {"type": "document", "ref": 2, "source": "sousse_fr.pdf", "page": 1, "score": 0.88}],
                "consulted": [], "tools_used": ["query_database"], "llm_calls": 3, "total_tokens": 900, "seconds": 2.1,
                "trace": [{"step": 0, "type": "guardrail", "check": "input", "result": "passed"},
                          {"step": 1, "type": "decision", "tool_calls": [{"tool": "query_database", "args": {"sql": "SELECT 1"}}], "draft_answer": ""},
                          {"step": 1, "type": "tool", "tool": "query_database", "args": {}, "observation": "5.0", "n_sources": 1, "error": None, "seconds": 0.01}]}


runner.AgentSystem = FakeSystem
at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_agent.py"), default_timeout=30)
at.run()
assert not at.exception, at.exception
at.chat_input[0].set_value("Combien coûte le Ribat ?").run()
assert not at.exception, at.exception
html = " ".join(m.value for m in at.markdown)
assert "Base SQL" in html and "sousse_fr.pdf" in html and "(0.880)" in html, html[-600:]
print("ok   app smoke test")
