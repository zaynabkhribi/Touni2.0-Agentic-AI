"""Calls the MCP SQL server (agent/mcp_sql_server.py) over stdio. One server process per call: simple and robust,
at the price of about a second of start-up time per query."""
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.config import ROOT


async def _call(name: str, arguments: dict) -> str:
    params = StdioServerParameters(command=sys.executable, args=["-m", "agent.mcp_sql_server"],
                                   cwd=str(ROOT), env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments)
            text = "".join(part.text for part in result.content if getattr(part, "type", "") == "text")
            if result.isError:
                raise RuntimeError(text or "MCP tool error")
            return text


def call_tool(name: str, arguments: dict) -> str:
    return asyncio.run(_call(name, arguments))


def list_tools() -> list[str]:
    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "agent.mcp_sql_server"],
                                       cwd=str(ROOT), env=dict(os.environ))
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return [t.name for t in (await session.list_tools()).tools]

    return asyncio.run(run())
