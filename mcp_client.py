"""Thin synchronous MCP client used by the Streamlit app and the agents.

Each call spawns mcp_server.py as a subprocess (stdio transport), opens an
MCP session, performs the operation, and shuts the server down again.
"""

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")


def _params():
    return StdioServerParameters(command=sys.executable, args=[SERVER_PATH])


async def _list_tools():
    async with stdio_client(_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return [
                {"name": t.name, "description": t.description or "", "schema": t.inputSchema}
                for t in result.tools
            ]


async def _call_tool(name, arguments):
    async with stdio_client(_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments)
            texts = [c.text for c in result.content if getattr(c, "text", None)]
            payload = "\n".join(texts)
            try:
                return json.loads(payload)
            except (json.JSONDecodeError, TypeError):
                return {"raw": payload}


def list_tools():
    """Return the live tool catalogue from the MCP server."""
    return asyncio.run(_list_tools())


def call_tool(name, arguments=None):
    """Call one MCP tool and return its result as a dict."""
    return asyncio.run(_call_tool(name, arguments or {}))
