"""Bonus (MCP): the SQL tool exposed through a Model Context Protocol server.

Run by hand to test:  python -m agent.mcp_sql_server   (stdio transport)
The agent starts it itself when USE_MCP_SQL=1 (see agent/mcp_client.py).
The same read-only protections as the local tool apply (agent/db.py)."""
import json
import sqlite3

from mcp.server.fastmcp import FastMCP

from agent import db

server = FastMCP("touni-sql")


@server.tool()
def query_database(sql: str) -> str:
    """Run one read-only SQLite SELECT query on the Touni tourism database. Returns JSON:
    {sql, columns, rows, truncated}, or {error, rejected} when the query fails or is not allowed."""
    try:
        return json.dumps(db.run_select(sql), ensure_ascii=False)
    except db.SQLRejected as error:
        return json.dumps({"error": str(error), "rejected": True}, ensure_ascii=False)
    except (sqlite3.Error, FileNotFoundError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)


@server.tool()
def describe_schema() -> str:
    """Describe the tables, columns and foreign keys of the database."""
    return db.schema_text()


if __name__ == "__main__":
    server.run()
