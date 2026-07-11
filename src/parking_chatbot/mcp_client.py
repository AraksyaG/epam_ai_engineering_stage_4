"""Client that calls the MCP server's ``record_reservation`` tool over stdio.

This demonstrates a real MCP round-trip: it launches the server as a subprocess,
speaks the MCP protocol, calls the tool, and returns the result. The admin service
uses this when ``USE_MCP=true``; otherwise it records via a direct in-process call to
``recorder`` (the fallback the brief explicitly allows). Both paths write identical
lines through the same core.
"""
from __future__ import annotations

import asyncio
import os
import sys

from .config import PROJECT_ROOT, get_settings


async def arecord_via_mcp(record: dict, token: str | None = None) -> str:
    """Async: connect to the MCP server, call the tool, return the written line."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    settings = get_settings()
    token = token if token is not None else settings.mcp_auth_token
    name = f"{record.get('first_name', '')} {record.get('last_name', '')}".strip()

    # Ensure the server subprocess can import the package whether or not it was
    # pip-installed: put the local `src` directory on PYTHONPATH.
    src_dir = str(PROJECT_ROOT / "src")
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = src_dir + os.pathsep + child_env.get("PYTHONPATH", "")

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "parking_chatbot.mcp_server"],
        env=child_env,
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "record_reservation",
                {
                    "name": name,
                    "car_number": record.get("car_number", ""),
                    "period": record.get("period", ""),
                    "approval_time": record.get("decided_at", ""),
                    "token": token or "",
                },
            )
            if result.isError:
                raise RuntimeError(f"MCP record_reservation failed: {result.content}")
            # The tool returns text content.
            return result.content[0].text if result.content else ""


def record_via_mcp(record: dict, token: str | None = None) -> str:
    """Synchronous wrapper around :func:`arecord_via_mcp`."""
    return asyncio.run(arecord_via_mcp(record, token))
