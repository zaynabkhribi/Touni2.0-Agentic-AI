"""Create and fill the SQLite database used by the SQL tool: python scripts/create_database.py
database/seed.sql holds the tables (CREATE TABLE) and the rows (INSERT); the old file is replaced."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.settings import DB_PATH

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    connection = sqlite3.connect(DB_PATH)
    connection.executescript((ROOT / "database" / "seed.sql").read_text(encoding="utf-8"))
    connection.commit()
    print(f"Database created: {DB_PATH}")
    tables = [r[0] for r in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    for table in tables:
        count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count} rows")
    problems = connection.execute("PRAGMA foreign_key_check").fetchall()
    print("Foreign key check:", "OK" if not problems else problems)
    connection.close()


if __name__ == "__main__":
    main()
