"""Tests of the MCP SQL server through a real stdio client. Run: python tests/test_mcp.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import mcp_client, settings
import agent.tools as tools


def test_mcp_tools_listed():
    assert sorted(mcp_client.list_tools()) == ["describe_schema", "query_database"]


def test_mcp_query_and_refusal():
    ok = json.loads(mcp_client.call_tool("query_database", {"sql": "SELECT COUNT(*) AS n FROM governorates"}))
    assert ok["rows"] == [[24]], ok
    refused = json.loads(mcp_client.call_tool("query_database", {"sql": "DROP TABLE governorates"}))
    assert refused.get("rejected") is True, refused


def test_agent_sql_tool_through_mcp():
    settings.USE_MCP_SQL = True
    try:
        text, sources = tools._sql("SELECT site_name FROM world_heritage_sites WHERE heritage_type = 'Natural'")
    finally:
        settings.USE_MCP_SQL = False
    assert "Ichkeul" in text and sources[0]["type"] == "sql", text


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
