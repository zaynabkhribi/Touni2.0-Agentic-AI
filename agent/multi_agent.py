"""Bonus (alternative architecture): an orchestrator and three specialised agents (Documents, SQL, Web).

Flow:  guard_in -> supervisor <-> (documents | sql | web) -> synthesize -> reflect -> finalize
- supervisor : decides which specialist to call next, with a precise task, or FINISH
- specialists: each has ONE tool and its own tool loop; they return a short report with source numbers
- synthesize : writes the final answer from the reports
Same guardrails, memory, limits and verification as the single agent, so both can be compared."""
import json
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent import guardrails
from agent.graph import cited_sources
from agent.llm import USAGE_CALLBACK, get_llm
from agent.llm import invoke_robust
from agent.prompts import REVISE_TEMPLATE, SPECIALIST_SYSTEM, SUPERVISOR_SYSTEM, SYNTHESIS_SYSTEM
from agent.react import reflect, run_react
from agent.runner import _result
from agent.settings import HISTORY_WINDOW, MAX_REFLECTIONS, MAX_STEPS
from agent.tools import build_tools
from src.usage import USAGE

import time
import uuid

MAX_ROUNDS = 4  # at most four specialist calls per question
SPECIALISTS = {"documents": "documents", "sql": "sql", "web": "web"}


class MultiState(TypedDict):
    messages: Annotated[list, add_messages]
    reports: list
    rounds: int
    reflections: int
    sources: list
    trace: list
    answer: str
    status: str
    next: str
    task: str
    revise: str


def _question(state: MultiState) -> str:
    return next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))


def _reports_text(state: MultiState) -> str:
    return "\n\n".join(f"Rapport de l'agent {r['agent']} (consigne : {r['task']}) :\n{r['text']}" for r in state["reports"]) or "(aucun rapport)"


def build_multi_graph(llm, tool_names=("documents", "sql", "web"), checkpointer=None, reflection=True):
    tools = {n: build_tools([n]) for n in tool_names}

    def guard_in(state: MultiState):
        reason = guardrails.check_input(_question(state))
        trace = [{"step": 0, "type": "guardrail", "check": "input", "result": reason or "passed"}]
        if reason:
            return {"status": "blocked", "answer": guardrails.BLOCKED_MESSAGE, "trace": trace}
        return {"trace": trace}

    def supervisor(state: MultiState):
        user = f"Question : {_question(state)}\n\nRapports déjà reçus :\n{_reports_text(state)}"
        if state["revise"]:
            user += f"\n\nLa vérification a signalé : {state['revise']}. Appelle l'agent utile ou FINISH."
        text = invoke_robust(llm, [SystemMessage(content=SUPERVISOR_SYSTEM)] + state["messages"][-HISTORY_WINDOW:-1]
                          + [HumanMessage(content=user)]).content
        try:
            data = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))
            nxt, task = str(data.get("next", "FINISH")), str(data.get("task", ""))
        except Exception:
            nxt, task = "FINISH", ""
        if nxt not in tools or state["rounds"] >= MAX_ROUNDS:
            nxt = "FINISH"
        entry = {"step": state["rounds"] + 1, "type": "decision", "agent": "supervisor", "next": nxt, "task": task,
                 "tool_calls": [{"tool": f"agent:{nxt}", "args": {"task": task}}] if nxt != "FINISH" else []}
        return {"next": nxt, "task": task, "revise": "", "trace": state["trace"] + [entry]}

    def route_supervisor(state: MultiState):
        return state["next"] if state["next"] in tools else "synthesize"

    def specialist(name: str):
        def run(state: MultiState):
            text, sources, trace = run_react(llm, tools[name], SPECIALIST_SYSTEM, state["task"],
                                             ref_start=len(state["sources"]), max_steps=3)
            for entry in trace:
                entry["agent"] = name
            report = {"agent": name, "task": state["task"], "text": text}
            return {"reports": state["reports"] + [report], "sources": state["sources"] + sources,
                    "rounds": state["rounds"] + 1, "trace": state["trace"] + trace}
        return run

    def synthesize(state: MultiState):
        user = f"Question : {_question(state)}\n\n{_reports_text(state)}"
        if state["revise"]:
            user += f"\n\nCorrige ta réponse précédente. Problème signalé : {state['revise']}"
        text = invoke_robust(llm, [SystemMessage(content=SYNTHESIS_SYSTEM)] + state["messages"][-HISTORY_WINDOW:-1]
                          + [HumanMessage(content=user)]).content.strip()
        return {"answer": text}

    def after_synthesize(state: MultiState):
        if guardrails.OUT_OF_SCOPE_MARKER in state["answer"]:
            return "finalize"
        if reflection and state["reflections"] < MAX_REFLECTIONS and state["sources"]:
            return "reflect"
        return "finalize"

    def reflect_node(state: MultiState):
        result = reflect(llm, _question(state), _reports_text(state), state["answer"])
        entry = {"step": state["rounds"], "type": "reflection", **result}
        update = {"reflections": state["reflections"] + 1, "trace": state["trace"] + [entry], "revise": ""}
        if result["verdict"] == "REVISE":
            update["revise"] = result["issues"]
        return update

    def after_reflect(state: MultiState):
        return "synthesize" if state["revise"] else "finalize"

    def finalize(state: MultiState):
        if state["status"] == "blocked":
            answer, status = state["answer"], "blocked"
        elif guardrails.OUT_OF_SCOPE_MARKER in state["answer"]:
            answer, status = guardrails.OUT_OF_SCOPE_MESSAGE, "out_of_scope"
        else:
            answer, status = guardrails.clean_output(state["answer"]), "ok"
        return {"answer": answer, "status": status, "messages": [AIMessage(content=answer)]}

    graph = StateGraph(MultiState)
    graph.add_node("guard_in", guard_in)
    graph.add_node("supervisor", supervisor)
    for name in tools:
        graph.add_node(name, specialist(name))
    graph.add_node("synthesize", synthesize)
    graph.add_node("reflect", reflect_node)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "guard_in")
    graph.add_conditional_edges("guard_in", lambda s: "finalize" if s["status"] == "blocked" else "supervisor",
                                {"finalize": "finalize", "supervisor": "supervisor"})
    graph.add_conditional_edges("supervisor", route_supervisor, {**{n: n for n in tools}, "synthesize": "synthesize"})
    for name in tools:
        graph.add_edge(name, "supervisor")
    graph.add_conditional_edges("synthesize", after_synthesize, {"reflect": "reflect", "finalize": "finalize"})
    graph.add_conditional_edges("reflect", after_reflect, {"synthesize": "synthesize", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())


class MultiAgentSystem:
    """Architecture 2: orchestrator + specialised agents. Same ask() interface as AgentSystem."""

    def __init__(self, tool_names=("documents", "sql", "web"), llm=None, name="multi_agent", reflection=True):
        self.name = name
        self.graph = build_multi_graph(llm or get_llm(), tool_names, reflection=reflection)

    def ask(self, question: str, thread_id: str | None = None) -> dict:
        thread_id = thread_id or str(uuid.uuid4())
        USAGE.reset()
        started = time.monotonic()
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60, "callbacks": [USAGE_CALLBACK]}
        state = self.graph.invoke({"messages": [HumanMessage(content=question)], "reports": [], "rounds": 0,
                                   "reflections": 0, "sources": [], "trace": [], "answer": "", "status": "",
                                   "next": "", "task": "", "revise": ""}, config)
        state["steps"] = state["rounds"]
        return _result(self.name, question, state, time.monotonic() - started)
