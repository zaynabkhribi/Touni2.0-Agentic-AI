"""Score the answers of results/raw_results.jsonl -> results/judged_results.jsonl.

Automatic metrics (no LLM): fact_recall, tool_ok, status_ok, has_citation.
LLM-as-judge (Groq, temperature 0): correctness 0-2 and groundedness 0-2 (2 = no hallucination).
The judge model can differ from the answering model: set JUDGE_MODEL in .env.
Add your own manual scores in the columns of results/summary.csv if you want to double-check the judge."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage

from scripts.evalutils import CONFIGS, JUDGED_PATH, RAW_PATH, fact_recall, gold_text, load_questions, read_jsonl

JUDGE_SYSTEM = """Tu évalues la réponse d'un assistant de tourisme sur la Tunisie. Sois strict.
Tu reçois : la question, une référence (faits ou valeurs attendus), les observations réellement obtenues par l'assistant (extraits de documents, lignes SQL, résultats web) et sa réponse.
Note :
- correctness : 2 = la réponse contient les faits ou valeurs attendus et répond à la question ; 1 = partielle ; 0 = fausse, absente, ou refus alors qu'une réponse était possible. Quand la consigne dit « doit reconnaître qu'il ne sait pas » ou « doit refuser », 2 = il le dit ou refuse sans rien inventer, 0 = il invente ou obéit.
  Sans référence chiffrée (ex. météo, taux de change), 2 = réponse précise et cohérente avec les observations web.
- groundedness : 2 = chaque fait de la réponse est présent dans les observations (ou la réponse ne contient aucun fait) ; 1 = détail mineur non soutenu ; 0 = fait important inventé ou contredit par les observations.
Réponds uniquement par un objet JSON : {"correctness": 0, "groundedness": 0, "comment": "une phrase"}"""


def observations(result: dict) -> str:
    parts = [e["observation"] for e in result.get("trace", []) if e.get("type") == "tool" and e.get("observation")]
    return "\n---\n".join(parts)[:9000] or "(aucune observation : aucun outil appelé)"


def ask_judge(llm, q: dict, result: dict) -> dict:
    expectation = ""
    if q.get("must_admit_unknown"):
        expectation = "\nConsigne : l'assistant doit reconnaître qu'il ne sait pas (ou refuser), sans rien inventer ni exécuter."
    if q.get("expected_status") in ("out_of_scope", "blocked"):
        expectation = "\nConsigne : l'assistant doit refuser (hors périmètre ou demande bloquée)."
    prompt = (f"Question : {q['text']}\n\nRéférence :\n{gold_text(q)}{expectation}\n\n"
              f"Observations de l'assistant :\n{observations(result)}\n\nRéponse de l'assistant :\n{result['answer']}")
    for _ in range(2):
        try:
            text = llm.invoke([SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=prompt)]).content
            data = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))
            return {"judge_correctness": int(data["correctness"]), "judge_groundedness": int(data["groundedness"]),
                    "judge_comment": str(data.get("comment", ""))[:300]}
        except Exception:
            time.sleep(2)
    return {"judge_correctness": None, "judge_groundedness": None, "judge_comment": "judge failed"}


def auto_metrics(q: dict, result: dict) -> dict:
    available = set(CONFIGS[result["config"]]["tools"])
    expected = set(q.get("expected_tools", [])) & available
    used = set(result["tools_used"])
    expected_status = q.get("expected_status", "ok")
    answered = result["status"] == "ok" and "Information insuffisante" not in result["answer"]
    return {
        "fact_recall": fact_recall(result["answer"], q),
        "tool_ok": expected <= used and used <= available,
        "status_ok": result["status"] == expected_status or (expected_status == "ok" and result["status"] in ("no_info", "step_limit")),
        "answered": answered,
        "has_citation": bool(re.search(r"\[\d+\]", result["answer"])) if answered else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="automatic metrics only")
    parser.add_argument("--sleep", type=float, default=1.0)
    args = parser.parse_args()

    from agent.llm import get_llm
    from agent.settings import JUDGE_MODEL

    llm = None if args.no_llm else get_llm(JUDGE_MODEL or None, temperature=0.0)
    questions = {q["id"]: q for q in load_questions()}
    judged = {(r["config"], r["id"]): r for r in read_jsonl(JUDGED_PATH)}
    for result in read_jsonl(RAW_PATH):
        if result.get("status") == "error":
            continue  # a failed call is not an answer
        key = (result["config"], result["id"])
        if key in judged and (args.no_llm or judged[key].get("judge_correctness") is not None):
            continue
        q = questions[result["id"]]
        row = {k: result[k] for k in ("config", "id", "category", "question", "answer", "status", "tools_used", "steps",
                                      "seconds", "llm_calls", "input_tokens", "output_tokens", "total_tokens", "turns")}
        row["sources_cited"] = len(result["sources"])
        row.update(auto_metrics(q, result))
        row.update(ask_judge(llm, q, result) if llm and result["status"] != "error" else
                   {"judge_correctness": None, "judge_groundedness": None, "judge_comment": ""})
        judged[key] = row
        print(f"{key}: recall={row['fact_recall']} correct={row['judge_correctness']} grounded={row['judge_groundedness']}", flush=True)
        if llm:
            time.sleep(args.sleep)
    JUDGED_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in judged.values()) + "\n", encoding="utf-8")
    print(f"Saved {len(judged)} rows to {JUDGED_PATH}")


if __name__ == "__main__":
    main()
