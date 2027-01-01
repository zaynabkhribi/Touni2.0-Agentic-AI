"""A small tool-calling loop (used by the planner agent and by the specialist agents of the multi-agent graph)
and the verification (reflection) step shared by both architectures."""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import invoke_robust
from agent.prompts import REFLECT_SYSTEM
from agent.settings import OBS_MAX_CHARS
from agent.tools import run_tool_calls


def run_react(llm, tools: list, system: str, task: str, ref_start: int, max_steps: int = 4, config=None):
    """Loop: the LLM calls tools until it answers. Returns (final text, sources, trace)."""
    bound = llm.bind_tools(tools)
    messages = [SystemMessage(content=system), HumanMessage(content=task)]
    sources, trace = [], []
    for step in range(1, max_steps + 1):
        ai = invoke_robust(bound, messages, config=config)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content, sources, trace
        tool_messages, new_sources, entries = run_tool_calls(ai, tools, ref_start + len(sources), step)
        messages.extend(tool_messages)
        sources.extend(new_sources)
        trace.extend(entries)
    messages.append(HumanMessage(content="Limite d'étapes atteinte. Écris maintenant ton rapport avec ce que tu as trouvé."))
    return invoke_robust(llm, messages, config=config).content, sources, trace


def reflect(llm, question: str, observations: str, answer: str, config=None) -> dict:
    """Ask the LLM to verify the answer against the observations. Returns {"verdict", "issues"}.
    Any parsing problem counts as OK (the check must never block an answer)."""
    prompt = f"Question : {question}\n\nObservations des outils :\n{observations[: OBS_MAX_CHARS * 2]}\n\nRéponse proposée :\n{answer}"
    try:
        text = invoke_robust(llm, [SystemMessage(content=REFLECT_SYSTEM), HumanMessage(content=prompt)], config=config).content
        match = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
        verdict = "REVISE" if str(data.get("verdict", "")).upper() == "REVISE" else "OK"
        return {"verdict": verdict, "issues": str(data.get("issues", ""))[:300]}
    except Exception:
        return {"verdict": "OK", "issues": ""}
