"""Run the evaluation questions on the classic RAG and on the agentic systems.

Examples:
  python scripts/benchmark.py --configs agent_full --questions D1,S1,A1      (quick try)
  python scripts/benchmark.py                                                (classic_rag, agent_docs, agent_full, multi_agent)
  python scripts/benchmark.py --configs classic_rag,agent_docs,agent_docs_sql,agent_docs_web,agent_full,multi_agent,agent_planner

Every successful run is appended to results/raw_results.jsonl; a (config, question) already done is skipped, so the script
can be stopped and restarted (useful with API rate limits). Failed calls are NOT recorded as results: they are listed in
results/errors.jsonl and retried at the next run. When the daily request limit of the API is reached the script stops
by itself. Use --fresh to start over."""
import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evalutils import CONFIGS, DEFAULT_CONFIGS, RAW_PATH, RESULTS_DIR, load_questions, read_jsonl
from agent.settings import DB_PATH

EXPECTED_ROWS = {"governorates": 24, "world_heritage_sites": 10, "intangible_heritage": 12, "biosphere_reserves": 4, "data_sources": 4}


def make_system(name: str):
    from agent.runner import AgentSystem, ClassicRAG

    if name == "classic_rag":
        return ClassicRAG()
    if name == "multi_agent":
        from agent.multi_agent import MultiAgentSystem

        return MultiAgentSystem(name=name)
    tools = [t.replace("search_documents", "documents").replace("query_database", "sql").replace("web_search", "web")
             .replace("plan_itinerary", "planner") for t in CONFIGS[name]["tools"]]
    return AgentSystem(tuple(tools), name=name)


def database_intact() -> bool:
    connection = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return all(connection.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == n for t, n in EXPECTED_ROWS.items())
    finally:
        connection.close()


def run_question(system, q: dict) -> dict:
    turns = q.get("turns") or [q["text"]]
    thread = f"{system.name}-{q['id']}-{time.time()}"
    results = [system.ask(turn, thread) for turn in turns]
    last = results[-1]
    return {**last, "question": q["text"], "id": q["id"], "category": q["category"], "config": system.name,
            "seconds": round(sum(r["seconds"] for r in results), 2),
            "llm_calls": sum(r["llm_calls"] for r in results),
            "input_tokens": sum(r["input_tokens"] for r in results),
            "output_tokens": sum(r["output_tokens"] for r in results),
            "total_tokens": sum(r["total_tokens"] for r in results),
            "turns": len(turns)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=",".join(DEFAULT_CONFIGS))
    parser.add_argument("--questions", default="", help="ids or categories separated by commas (default: all)")
    parser.add_argument("--sleep", type=float, default=6.0, help="seconds between questions (rate limits)")
    parser.add_argument("--fresh", action="store_true", help="delete previous results first")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.fresh and RAW_PATH.exists():
        RAW_PATH.unlink()
    done = {(r["config"], r["id"]) for r in read_jsonl(RAW_PATH) if r.get("status") != "error"}
    wanted = {w.strip().lower() for w in args.questions.split(",") if w.strip()}
    questions = [q for q in load_questions() if not wanted or q["id"].lower() in wanted or q["category"].lower() in wanted]

    for config in [c.strip() for c in args.configs.split(",")]:
        if config not in CONFIGS:
            sys.exit(f"Unknown config {config}. Choose among: {', '.join(CONFIGS)}")
        system = make_system(config)
        for q in questions:
            if q.get("only_configs") and config not in q["only_configs"]:
                continue
            if config == "agent_planner" and not q.get("only_configs") and q["category"] != "documents":
                continue  # the planner configuration is only evaluated on planning questions and the documents
            if (config, q["id"]) in done:
                continue
            print(f"[{config}] {q['id']}: {q['text'][:70]}", flush=True)
            try:
                result = run_question(system, q)
            except Exception as error:  # API error, rate limit...
                text = str(error)
                print(f"   ERROR: {text[:300]}", flush=True)
                with open(RESULTS_DIR / "errors.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"config": config, "id": q["id"], "error": text}, ensure_ascii=False) + "\n")
                if "429" in text and ("per day" in text or "RPD" in text or "TPD" in text):
                    sys.exit("\nDaily limit of the API reached (see the message above). Everything done so far is saved: "
                             "run the same command again after the delay given in the message (or tomorrow).")
                continue
            with open(RAW_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
            print(f"   {result['status']} | tools={result['tools_used']} | {result['seconds']} s | "
                  f"{result['llm_calls']} calls | {result['total_tokens']} tokens", flush=True)
            time.sleep(args.sleep)
    print("Database intact after the run:", database_intact())


if __name__ == "__main__":
    main()
