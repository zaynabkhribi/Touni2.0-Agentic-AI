"""Clean results/ before a new benchmark: removes failed calls (status error) and rows that were produced with an
older version of the questions (same id but different text) or of the database. Writes a backup first.

  python scripts/clean_results.py
  python scripts/clean_results.py --drop agent_docs,agent_full     (also forget these configurations, to run them again)
  python scripts/clean_results.py --drop-rows agent_docs:S2,agent_docs:S3   (forget single results)"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

from scripts.evalutils import JUDGED_PATH, RAW_PATH, load_questions, read_jsonl

OLD_DB_MARKERS = ("données illustratives", "FROM attractions", "FROM cities", "transport_routes", "unknown_tool")


def keep(row: dict, texts: dict, drop: set, drop_rows: set = frozenset()) -> bool:
    if f"{row.get('config')}:{row.get('id')}" in drop_rows:
        return False
    if row.get("config") in drop:
        return False
    if row.get("status") == "error":
        return False
    if row.get("id") not in texts or texts[row["id"]] != row.get("question"):
        return False
    return not any(m in json.dumps(row, ensure_ascii=False) for m in OLD_DB_MARKERS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drop", default="", help="configurations to forget, separated by commas")
    parser.add_argument("--drop-rows", default="", help="config:id pairs to forget, separated by commas")
    args = parser.parse_args()
    drop_rows = {c.strip() for c in args.drop_rows.split(",") if c.strip()}
    drop = {c.strip() for c in args.drop.split(",") if c.strip()}
    texts = {q["id"]: q["text"] for q in load_questions()}
    for path in (RAW_PATH, JUDGED_PATH):
        rows = read_jsonl(path)
        if not rows:
            continue
        shutil.copy(path, path.with_suffix(".bak.jsonl"))
        kept = [r for r in rows if keep(r, texts, drop, drop_rows)]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        print(f"{path.name}: {len(rows)} rows, {len(kept)} kept, {len(rows) - len(kept)} removed (backup: {path.with_suffix('.bak.jsonl').name})")


if __name__ == "__main__":
    main()
