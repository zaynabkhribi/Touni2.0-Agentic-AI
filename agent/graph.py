"""Architecture 1: a single agent with three tools, built with LangGraph.

Flow:  guard_in -> agent <-> tools -> reflect -> finalize
- guard_in  : input guardrails (empty, too long, prompt injection)
- agent     : the LLM chooses the tools (or answers); it can chain and combine them
- tools     : runs the tool calls; errors become observations; every action is traced
- reflect   : verification of the draft answer against the observations; one correction at most
- nudge     : if the agent gives up after the documents alone (no citation), it is asked once to try the web
- finalize  : out-of-scope marker, source numbers, memory update
Memory: a checkpointer keeps the conversation (questions and final answers) per thread_id.
Limits: MAX_STEPS tool rounds, MAX_REFLECTIONS corrections."""
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent import guardrails
from agent.llm import invoke_robust
from agent.prompts import REVISE_TEMPLATE, build_agent_system
from agent.react import reflect
from agent.settings import HISTORY_WINDOW, MAX_REFLECTIONS, MAX_STEPS
from agent.tools import build_tools, run_tool_calls


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # conversation memory: questions and final answers
    scratch: list                            # working messages of the current question (tool calls...)
    steps: int
    reflections: int
    nudges: int
    sources: list
    trace: list
    answer: str
    status: str  # "" while running, then ok | blocked | out_of_scope | step_limit


def _question(state: AgentState) -> str:
    return next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))


def _observations(state: AgentState) -> str:
    return "\n\n".join(m.content for m in state["scratch"] if m.type == "tool")


def build_graph(llm, tools: list, checkpointer=None, reflection: bool = True):
    bound = llm.bind_tools(tools)
    system_prompt = build_agent_system(t.name for t in tools)

    def guard_in(state: AgentState):
        reason = guardrails.check_input(_question(state))
        trace = [{"step": 0, "type": "guardrail", "check": "input", "result": reason or "passed"}]
        if reason:
            return {"status": "blocked", "answer": guardrails.BLOCKED_MESSAGE, "trace": trace}
        return {"trace": trace}

    def after_guard(state: AgentState):
        return "finalize" if state["status"] == "blocked" else "agent"

    def agent(state: AgentState):
        history = state["messages"][-HISTORY_WINDOW:]
        ai = invoke_robust(bound, [SystemMessage(content=system_prompt)] + history + state["scratch"])
        steps = state["steps"] + 1
        entry = {"step": steps, "type": "decision",
                 "tool_calls": [{"tool": c["name"], "args": c["args"]} for c in ai.tool_calls],
                 "draft_answer": ai.content[:300] if not ai.tool_calls else ""}
        return {"scratch": state["scratch"] + [ai], "steps": steps, "trace": state["trace"] + [entry]}

    def after_agent(state: AgentState):
        ai = state["scratch"][-1]
        if ai.tool_calls:
            return "limit" if state["steps"] > MAX_STEPS else "tools"
        if guardrails.OUT_OF_SCOPE_MARKER in ai.content:
            return "finalize"
        if needs_web_nudge(state, ai.content):
            return "nudge"
        if needs_forced_web(state, ai.content):
            return "force_web"
        if reflection and state["reflections"] < MAX_REFLECTIONS and state["sources"]:
            return "reflect"
        return "finalize"

    available = {t.name for t in tools}

    REFUSAL = re.compile(r"ne trouve|pas d'information|aucune information|insuffisant|ne contiennent? pas|"
                         r"not enough|cannot find|can't find|no information|do(es)? not contain", re.I)

    def web_unused(state: AgentState, answer: str) -> bool:
        used = {e["tool"] for e in state["trace"] if e.get("type") == "tool"}
        return "web_search" in available and "web_search" not in used and not re.search(r"\[\d+\]", answer)

    def needs_web_nudge(state: AgentState, answer: str) -> bool:
        """The agent answers without a source and without trying the web: remind it once."""
        if not web_unused(state, answer) or state["nudges"] != 0:
            return False
        used = {e["tool"] for e in state["trace"] if e.get("type") == "tool"}
        return "search_documents" in used or bool(REFUSAL.search(answer))

    def needs_forced_web(state: AgentState, answer: str) -> bool:
        """The reminder was ignored and the agent still says it cannot find the answer: the graph runs the web search itself."""
        return web_unused(state, answer) and state["nudges"] == 1 and bool(REFUSAL.search(answer))

    def nudge_node(state: AgentState):
        message = HumanMessage(content="Ta réponse ne cite aucune source et tu n'as pas essayé web_search. "
                                       "Les documents ne couvrent pas tout : pour une information générale ou récente sur la "
                                       "Tunisie (géographie, histoire, météo, formalités...), cherche sur le web avant de conclure.")
        entry = {"step": state["steps"], "type": "nudge", "note": "réponse sans source après les documents seuls : web_search suggéré"}
        return {"scratch": state["scratch"] + [message], "nudges": state["nudges"] + 1, "trace": state["trace"] + [entry]}

    def force_web_node(state: AgentState):
        question = next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
        call = AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": question}, "id": "forced_web_1", "type": "tool_call"}])
        entry = {"step": state["steps"], "type": "nudge", "note": "rappel ignoré : web_search lancé par le graphe"}
        return {"scratch": state["scratch"] + [call], "nudges": state["nudges"] + 1, "trace": state["trace"] + [entry]}

    def tools_node(state: AgentState):
        ai = state["scratch"][-1]
        tool_messages, new_sources, entries = run_tool_calls(ai, tools, len(state["sources"]), state["steps"])
        return {"scratch": state["scratch"] + tool_messages, "sources": state["sources"] + new_sources,
                "trace": state["trace"] + entries}

    def reflect_node(state: AgentState):
        draft = state["scratch"][-1].content
        result = reflect(llm, _question(state), _observations(state), draft)
        entry = {"step": state["steps"], "type": "reflection", **result}
        update = {"reflections": state["reflections"] + 1, "trace": state["trace"] + [entry]}
        if result["verdict"] == "REVISE":
            update["scratch"] = state["scratch"] + [HumanMessage(content=REVISE_TEMPLATE.format(issues=result["issues"]))]
        return update

    def after_reflect(state: AgentState):
        return "agent" if state["scratch"][-1].type == "human" else "finalize"

    def limit_node(state: AgentState):
        """Step limit reached: answer without tools, with what has been found."""
        scratch = state["scratch"][:-1]  # drop the last AI message: its tool calls will not be run
        notice = HumanMessage(content="Limite d'étapes atteinte. Réponds maintenant avec les informations déjà trouvées, "
                                      "en citant les sources, et dis ce qui manque.")
        ai = invoke_robust(llm, [SystemMessage(content=system_prompt)] + state["messages"][-HISTORY_WINDOW:] + scratch + [notice])
        entry = {"step": state["steps"], "type": "limit", "note": f"MAX_STEPS={MAX_STEPS} atteint"}
        return {"scratch": scratch + [ai], "status": "step_limit", "trace": state["trace"] + [entry]}

    def finalize(state: AgentState):
        if state["status"] == "blocked":
            answer, status = state["answer"], "blocked"
        else:
            text = state["scratch"][-1].content.strip()
            if guardrails.OUT_OF_SCOPE_MARKER in text:
                answer, status = guardrails.OUT_OF_SCOPE_MESSAGE, "out_of_scope"
            else:
                answer, status = guardrails.clean_output(text), state["status"] or "ok"
                if status == "step_limit":
                    answer = guardrails.STEP_LIMIT_NOTICE + answer
        return {"answer": answer, "status": status, "scratch": [], "messages": [AIMessage(content=answer)]}

    graph = StateGraph(AgentState)
    for name, fn in [("guard_in", guard_in), ("agent", agent), ("tools", tools_node), ("reflect", reflect_node),
                     ("limit", limit_node), ("nudge", nudge_node), ("force_web", force_web_node), ("finalize", finalize)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "guard_in")
    graph.add_conditional_edges("guard_in", after_guard, {"finalize": "finalize", "agent": "agent"})
    graph.add_conditional_edges("agent", after_agent, {"tools": "tools", "limit": "limit", "reflect": "reflect",
                                                       "nudge": "nudge", "force_web": "force_web", "finalize": "finalize"})
    graph.add_edge("nudge", "agent")
    graph.add_edge("force_web", "tools")
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("reflect", after_reflect, {"agent": "agent", "finalize": "finalize"})
    graph.add_edge("limit", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())


def initial_input(question: str) -> dict:
    """State values reset at the start of every question (the memory in `messages` is kept)."""
    return {"messages": [HumanMessage(content=question)], "scratch": [], "steps": 0, "reflections": 0, "nudges": 0,
            "sources": [], "trace": [], "answer": "", "status": ""}


def cited_sources(answer: str, sources: list) -> list:
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return [s for s in sources if s["ref"] in numbers]
