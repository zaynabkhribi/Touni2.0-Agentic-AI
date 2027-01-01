"""Read-only access to the SQLite database.

Four layers keep the SQL tool read-only, whatever the LLM writes:
1. the text must be one single SELECT (or WITH ... SELECT) statement;
2. forbidden keywords are rejected;
3. the file is opened in read-only mode (mode=ro) with PRAGMA query_only;
4. a SQLite authorizer only allows reading operations.
"""
import re
import sqlite3
import time

from agent.settings import DB_PATH, SQL_MAX_ROWS, SQL_TIMEOUT_S

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate|"
    r"grant|revoke|begin|commit|rollback|savepoint|trigger)\b",
    re.IGNORECASE,
)
ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class SQLRejected(ValueError):
    """The query is not allowed (not a read-only SELECT)."""


def validate_select(sql: str) -> str:
    """Return the cleaned query, or raise SQLRejected."""
    cleaned = (sql or "").strip()
    cleaned = re.sub(r";\s*$", "", cleaned)
    if not cleaned:
        raise SQLRejected("Requête vide.")
    without_strings = re.sub(r"'(?:[^']|'')*'", "''", cleaned)
    without_comments = re.sub(r"--[^\n]*|/\*.*?\*/", " ", without_strings, flags=re.DOTALL)
    if ";" in without_comments:
        raise SQLRejected("Une seule instruction SQL est autorisée.")
    if not re.match(r"^\s*(select|with)\b", without_comments, re.IGNORECASE):
        raise SQLRejected("Seules les requêtes SELECT sont autorisées (lecture seule).")
    match = FORBIDDEN.search(without_comments)
    if match:
        raise SQLRejected(f"Mot-clé interdit : {match.group(0).upper()} (lecture seule).")
    return cleaned


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def connect_readonly() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Base introuvable : {DB_PATH}. Lancez : python scripts/create_database.py")
    connection = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    connection.set_authorizer(_authorizer)
    return connection


def run_select(sql: str, max_rows: int = SQL_MAX_ROWS) -> dict:
    """Run a validated SELECT. Returns {sql, columns, rows, truncated}. Raises SQLRejected or sqlite3.Error."""
    query = validate_select(sql)
    connection = connect_readonly()
    try:
        started = time.monotonic()
        connection.set_progress_handler(lambda: 1 if time.monotonic() - started > SQL_TIMEOUT_S else 0, 10000)
        cursor = connection.execute(query)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(max_rows + 1)
    finally:
        connection.close()
    truncated = len(rows) > max_rows
    return {"sql": query, "columns": columns, "rows": [list(r) for r in rows[:max_rows]], "truncated": truncated}


def schema_text() -> str:
    """Schema description given to the LLM (tables, columns, foreign keys and allowed values)."""
    return (
        "Base SQLite de référence sur la Tunisie (lecture seule), noms en anglais, vérifiée le 2026-12-27.\n"
        "data_sources(source_id PK, organization, dataset_name, source_url, last_checked)\n"
        "governorates(governorate_id PK, name, country, source_id FK->data_sources)  -- les 24 gouvernorats\n"
        "world_heritage_sites(site_id PK, site_name, inscription_year, heritage_type IN ('Cultural','Natural'), "
        "source_id FK->data_sources)  -- patrimoine mondial UNESCO\n"
        "intangible_heritage(heritage_id PK, element_name, inscription_year, list_name, "
        "source_id FK->data_sources)  -- patrimoine culturel immatériel UNESCO\n"
        "biosphere_reserves(reserve_id PK, reserve_name, programme, source_id FK->data_sources)  -- réserves de biosphère\n"
        "Pas de prix, de durées ni de trajets dans cette base. Pour citer l'origine d'une donnée, joindre data_sources "
        "(organization, source_url). Les noms de sites sont en anglais (ex. 'Medina of Sousse', 'Kairouan', "
        "'Djerba: Testimony to a settlement pattern in an island territory') : utiliser LIKE '%Sousse%'."
    )
