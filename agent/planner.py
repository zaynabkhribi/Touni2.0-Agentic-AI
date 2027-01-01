"""Bonus (extra agent): the itinerary planner.

It is a second agent, used by the main agent as a tool (`plan_itinerary`). It has its own prompt, its own
tool loop, and uses the documents (what to see) and the SQL database (UNESCO listing of the sites) to build a day-by-day plan.
Value added: the main agent would need many calls to plan several days; the planner does the searches and the
balanced day-by-day split in one dedicated loop."""
import re
from collections import Counter

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.prompts import PLANNER_SYSTEM
from agent.react import run_react
from agent.tools import build_tools


class PlannerInput(BaseModel):
    city: str = Field(description="Ville à visiter (Sousse, Djerba, Tozeur...).")
    days: int = Field(default=1, description="Nombre de jours (1 à 3).", ge=1, le=3)
    interests: str = Field(default="", description="Centres d'intérêt (histoire, plage, famille...).")


def planner_tool(llm):
    tools = build_tools(("documents", "sql"))

    def plan(city: str, days: int = 1, interests: str = ""):
        task = f"Planifie {days} jour(s) à {city}. Centres d'intérêt : {interests or 'aucun en particulier'}."
        text, sources, trace = run_react(llm, tools, PLANNER_SYSTEM, task, ref_start=0, max_steps=5)
        used = Counter(e["tool"] for e in trace if e.get("type") == "tool")
        header = "(Agent planificateur, outils utilisés : " + (", ".join(f"{k}×{v}" for k, v in used.items()) or "aucun") + ")\n"
        # local source numbers [n] become [#n] so that the caller can renumber them
        return header + re.sub(r"\[(\d+)\]", r"[#\1]", text), sources

    return StructuredTool.from_function(
        func=plan, name="plan_itinerary", args_schema=PlannerInput, response_format="content_and_artifact",
        description="Agent planificateur : construit un itinéraire jour par jour (lieux, classement UNESCO) "
                    "pour une ville. À utiliser quand l'utilisateur demande un programme ou un itinéraire.")
