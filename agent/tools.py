"""The three tools of the agent (documents, SQL, web) and the helper that runs tool calls.

Each tool returns (text for the LLM, list of sources). In the text, sources are numbered [#1], [#2]...
locally; run_tool_calls() renumbers them so that numbers are unique over the whole question."""
import json
import re
import time

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent import db
from agent import settings
from agent.settings import OBS_MAX_CHARS, WEB_MAX_RESULTS, WEB_SNIPPET_CHARS
from src.config import MIN_SCORE, PLACE_FILTER, TOP_K


# ---------- Documents

class DocumentsInput(BaseModel):
    query: str = Field(description="Requête de recherche, courte, avec les noms de lieux (ex: 'Que voir à Sousse ?').")


def _documents(query: str):
    from src.retriever import find_places, retrieve, retrieve_for_places

    groups = find_places(query) if PLACE_FILTER else []
    chunks = retrieve_for_places(query, TOP_K, groups) if groups else retrieve(query, TOP_K)
    if not chunks:
        return "Aucun passage trouvé dans les documents. Reformule la requête.", []
    best = max(c["score"] for c in chunks)
    if best < MIN_SCORE:
        return (f"Aucun passage assez pertinent (meilleur score {best:.3f} < seuil {MIN_SCORE}). "
                "Reformule la requête (autres mots, autre langue) ou utilise une autre source."), []
    lines, sources = [], []
    for n, c in enumerate(chunks, start=1):
        lines.append(f"[#{n}] ({c['source']}, page {c['page']}) {c['text']}")
        sources.append({"type": "document", "source": c["source"], "page": c["page"], "score": c["score"]})
    return "\n\n".join(lines), sources


# ---------- SQL

class SQLInput(BaseModel):
    sql: str = Field(description="Une seule requête SQLite SELECT (jointures, filtres, agrégations autorisés).")


def _format_rows(result: dict) -> str:
    header = " | ".join(result["columns"])
    body = "\n".join(" | ".join("NULL" if v is None else str(v) for v in row) for row in result["rows"])
    note = f"\n(résultat tronqué à {len(result['rows'])} lignes)" if result["truncated"] else ""
    if not result["rows"]:
        return "Requête valide mais aucune ligne ne correspond. Vérifie les filtres (noms exacts des villes, catégories)."
    return f"{header}\n{body}{note}"


def _sql_local(sql: str) -> dict:
    return db.run_select(sql)


def _sql_mcp(sql: str) -> dict:
    from agent.mcp_client import call_tool

    return json.loads(call_tool("query_database", {"sql": sql}))


def _sql(sql: str):
    try:
        result = _sql_mcp(sql) if settings.USE_MCP_SQL else _sql_local(sql)
    except db.SQLRejected as error:
        return f"REQUÊTE REFUSÉE : {error}", []
    except Exception as error:  # SQL syntax error, unknown column...
        return f"ERREUR SQL : {error}. Corrige la requête à partir du schéma.", []
    if "error" in result:
        if result.get("rejected"):
            return f"REQUÊTE REFUSÉE : {result['error']}", []
        return f"ERREUR SQL : {result['error']}. Corrige la requête à partir du schéma.", []
    text = "[#1] Résultat SQL (base de référence Touni, sources UNESCO et UNICEF) :\n" + _format_rows(result)
    return text, [{"type": "sql", "sql": result["sql"], "columns": result["columns"], "rows": result["rows"][:10]}]


# ---------- Web

class WebInput(BaseModel):
    query: str = Field(description="Requête de recherche web, de préférence en anglais, avec 'Tunisia'.")


def _web_search_raw(query: str) -> list[dict]:
    from ddgs import DDGS

    raw = DDGS(timeout=10).text(query, max_results=WEB_MAX_RESULTS)
    results = []
    for r in raw or []:
        url = r.get("href") or r.get("url") or ""
        snippet = (r.get("body") or r.get("snippet") or "")[:WEB_SNIPPET_CHARS]
        if url.startswith(("http://", "https://")) and snippet:  # web content is untrusted: normal links only
            results.append({"title": r.get("title") or url, "url": url, "snippet": snippet})
    return results


def _web(query: str):
    results = _web_search_raw(query)
    if not results:
        return "Aucun résultat web. Reformule la requête (autres mots, plus simple).", []
    lines, sources = [], []
    for n, r in enumerate(results, start=1):
        lines.append(f"[#{n}] {r['title']} ({r['url']}) : {r['snippet']}")
        sources.append({"type": "web", "title": r["title"], "url": r["url"]})
    return "<web_results>\n" + "\n".join(lines) + "\n</web_results>", sources


# ---------- Tool objects

def _make(func, name, description, schema):
    def run(**kwargs):
        return func(**kwargs)

    return StructuredTool.from_function(func=run, name=name, description=description, args_schema=schema,
                                        response_format="content_and_artifact")


def documents_tool():
    return _make(_documents, "search_documents",
                 "Cherche dans les documents PDF du corpus (guides touristiques sur Sousse, Djerba, Tozeur, "
                 "gastronomie tunisienne, brochure générale). À utiliser pour : que voir, que faire, histoire, "
                 "plats, conseils pratiques.", DocumentsInput)


def sql_tool():
    return _make(_sql, "query_database",
                 "Interroge la base SQL de référence (lecture seule) : sites du patrimoine mondial UNESCO et années "
                 "d'inscription, patrimoine culturel immatériel, réserves de biosphère, 24 gouvernorats, sources des données. "
                 "Écris une requête SQLite SELECT.\n"
                 + db.schema_text(), SQLInput)


def web_tool():
    return _make(_web, "web_search",
                 "Recherche sur le web pour des informations externes ou récentes (météo, événements, taux de "
                 "change, formalités, prix actuels) absentes des documents et de la base.", WebInput)


def build_tools(names=("documents", "sql", "web")) -> list:
    factory = {"documents": documents_tool, "sql": sql_tool, "web": web_tool}
    return [factory[n]() for n in names]


# ---------- Running tool calls

def _renumber(text: str, offset: int) -> str:
    return re.sub(r"\[#(\d+)\]", lambda m: f"[{int(m.group(1)) + offset}]", text)


def run_tool_calls(message: AIMessage, tools: list, ref_start: int, step: int):
    """Execute every tool call of an AI message.
    Returns (tool_messages, sources_with_ref, trace_entries). Errors become observations, never crashes."""
    by_name = {t.name: t for t in tools}
    tool_messages, new_sources, trace = [], [], []
    ref = ref_start
    for call in message.tool_calls:
        started = time.monotonic()
        error = None
        sources = []
        tool = by_name.get(call["name"])
        if tool is None:
            content, error = f"Outil inconnu : {call['name']}. Outils disponibles : {', '.join(by_name)}.", "unknown_tool"
        else:
            try:
                result = tool.invoke(call)  # a full tool call returns a ToolMessage with the artifact (sources)
                content, sources = result.content, result.artifact or []
            except Exception as exc:
                content, error = f"ERREUR de l'outil : {exc}", type(exc).__name__
                sources = []
        content = _renumber(content, ref)
        for i, s in enumerate(sources, start=1):
            new_sources.append({**s, "ref": ref + i})
        ref += len(sources)
        shown = content if len(content) <= OBS_MAX_CHARS else content[:OBS_MAX_CHARS] + "\n[...tronqué]"
        tool_messages.append(ToolMessage(content=shown, tool_call_id=call["id"], name=call["name"],
                                         status="error" if error else "success"))
        trace.append({"step": step, "type": "tool", "tool": call["name"], "args": call["args"],
                      "observation": shown, "n_sources": len(sources), "error": error,
                      "seconds": round(time.monotonic() - started, 3)})
    return tool_messages, new_sources, trace
