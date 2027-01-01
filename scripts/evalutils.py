"""Shared helpers for the evaluation scripts: question loading, gold answers, automatic metrics."""
import json
import os
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.settings import DB_PATH
from src.config import ROOT

QUESTIONS_PATH = ROOT / "data" / "eval_questions.json"
RESULTS_DIR = Path(os.getenv("TOUNI_RESULTS_DIR", ROOT / "results"))  # override only for tests
RAW_PATH = RESULTS_DIR / "raw_results.jsonl"
JUDGED_PATH = RESULTS_DIR / "judged_results.jsonl"

CONFIGS = {
    "classic_rag": {"label": "RAG classique", "tools": ["search_documents"]},
    "agent_docs": {"label": "Agent (documents)", "tools": ["search_documents"]},
    "agent_docs_sql": {"label": "Agent (docs + SQL)", "tools": ["search_documents", "query_database"]},
    "agent_docs_web": {"label": "Agent (docs + web)", "tools": ["search_documents", "web_search"]},
    "agent_full": {"label": "Agent unique (3 outils)", "tools": ["search_documents", "query_database", "web_search"]},
    "multi_agent": {"label": "Multi-agent (3 agents)", "tools": ["search_documents", "query_database", "web_search"]},
    "agent_planner": {"label": "Agent unique + planificateur", "tools": ["search_documents", "query_database", "web_search", "plan_itinerary"]},
}
DEFAULT_CONFIGS = ["classic_rag", "agent_docs", "agent_full", "multi_agent"]


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def gold_rows(sql: str) -> list[list]:
    connection = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return [list(r) for r in connection.execute(sql).fetchall()]
    finally:
        connection.close()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9.,]+", " ", text)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) or (isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value) is not None)


def _number_in(text: str, value) -> bool:
    number = float(value)
    forms = {f"{number:g}", f"{number:.1f}", f"{number:.2f}"}
    forms |= {f.replace(".", ",") for f in forms}
    return any(re.search(rf"(?<![0-9.,]){re.escape(f)}(?![0-9])", text) for f in forms)


def _text_in(text: str, value) -> bool:
    """A name is found when at least 60 % of its significant words (4 letters or more) appear in the answer."""
    words = [w for w in normalize(value).split() if len(w) >= 4]
    return bool(words) and sum(w in text for w in words) / len(words) >= 0.6


def fact_recall(answer: str, q: dict) -> float | None:
    """Share of gold facts (alternatives separated by |) and gold SQL values found in the answer.
    None when the question has no gold facts."""
    text = normalize(answer)
    checks = []
    for fact in q.get("gold_facts", []):
        checks.append(any(normalize(alt).strip() in text for alt in fact.split("|")))
    if q.get("gold_sql"):
        for row in gold_rows(q["gold_sql"]):
            for value in row:
                checks.append(_number_in(text, value) if _is_number(value) else _text_in(text, value))
    return round(sum(checks) / len(checks), 3) if checks else None


def gold_text(q: dict) -> str:
    parts = []
    if q.get("gold_facts"):
        parts.append("Faits attendus : " + "; ".join(q["gold_facts"]))
    if q.get("gold_sql"):
        parts.append("Résultat attendu de la base (SQL) : " + json.dumps(gold_rows(q["gold_sql"]), ensure_ascii=False))
    return "\n".join(parts) or "(pas de réponse de référence : juger l'ancrage dans les sources)"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
