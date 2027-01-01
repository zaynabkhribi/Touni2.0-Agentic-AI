"""One interface for every system compared in the study: ask(question, thread_id) -> result dict.

Result keys: system, question, answer, status, sources (cited), consulted (all sources seen), tools_used,
trace, steps, seconds, llm_calls, input_tokens, output_tokens, total_tokens."""
import time
import uuid

from langgraph.checkpoint.memory import MemorySaver

from agent import graph as single
from agent.graph import cited_sources
from agent.llm import USAGE_CALLBACK, get_llm
from agent.tools import build_tools
from src.usage import USAGE


def _tools_used(trace: list) -> list[str]:
    return [e["tool"] for e in trace if e.get("type") == "tool"]


class AgentSystem:
    """Architecture 1: single agent. `tool_names` chooses the tools (documents, sql, web, planner)."""

    def __init__(self, tool_names=("documents", "sql", "web"), llm=None, name="agent", reflection=True):
        self.name = name
        self.llm = llm or get_llm()
        self.tools = build_tools([t for t in tool_names if t != "planner"])
        if "planner" in tool_names:
            from agent.planner import planner_tool

            self.tools.append(planner_tool(self.llm))
        self.checkpointer = MemorySaver()
        self.graph = single.build_graph(self.llm, self.tools, self.checkpointer, reflection=reflection)

    def ask(self, question: str, thread_id: str | None = None) -> dict:
        thread_id = thread_id or str(uuid.uuid4())
        USAGE.reset()
        started = time.monotonic()
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60, "callbacks": [USAGE_CALLBACK]}
        state = self.graph.invoke(single.initial_input(question), config)
        return _result(self.name, question, state, time.monotonic() - started)


def _result(name: str, question: str, state: dict, seconds: float) -> dict:
    answer = state["answer"]
    trace = state["trace"]
    return {"system": name, "question": question, "answer": answer, "status": state["status"],
            "sources": cited_sources(answer, state["sources"]), "consulted": state["sources"],
            "tools_used": _tools_used(trace), "trace": trace, "steps": state.get("steps", 0),
            "seconds": round(seconds, 2), **USAGE.snapshot()}


class ClassicRAG:
    """The RAG of the previous mini-project (src/pipeline.py), wrapped with the same interface."""

    name = "classic_rag"

    def ask(self, question: str, thread_id: str | None = None) -> dict:
        from src.pipeline import answer_question

        USAGE.reset()
        started = time.monotonic()
        result = answer_question(question)
        seconds = time.monotonic() - started
        sources = [{"type": "document", "ref": s["ref"], "source": s["source"], "page": s["page"], "score": s["score"]}
                   for s in result["sources"]]
        trace = [{"step": 1, "type": "tool", "tool": "search_documents", "args": {"query": result["search_query"]},
                  "observation": "\n".join(f"[{i}] ({c['source']}, page {c['page']}) {c['text'][:400]}" for i, c in enumerate(result["chunks"], 1))
                                 or "Aucun passage",
                  "n_sources": len(result["chunks"]), "error": None, "seconds": 0}]
        return {"system": self.name, "question": question, "answer": result["answer"],
                "status": "no_info" if result["refused"] else "ok", "sources": sources, "consulted": sources,
                "tools_used": ["search_documents"], "trace": trace, "steps": 1, "seconds": round(seconds, 2),
                **USAGE.snapshot()}
