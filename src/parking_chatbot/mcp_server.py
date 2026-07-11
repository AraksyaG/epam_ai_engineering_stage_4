"""MCP server that records confirmed reservations to a file.

MCP (Model Context Protocol) is an open standard that lets AI applications call
external "tools" over a well-defined protocol. We build a small server with the
official Python SDK's ``FastMCP`` helper and expose a single tool,
``record_reservation``, which appends an approved booking to a text file in the
required format.

Run it (stdio transport, the MCP default):

    poetry run parking-mcp-server
    # or:  python -m parking_chatbot.mcp_server

The heavy lifting (validation, auth, path confinement, locking) lives in
``recorder.py``; this module is just the MCP transport wrapper.
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from . import recorder

mcp = FastMCP("smartpark-recorder")


def _record_impl(
    name: str, car_number: str, period: str, approval_time: str = "", token: str = ""
) -> str:
    """Shared implementation (kept plain so it is directly unit-testable)."""
    try:
        return recorder.record_reservation(
            name=name,
            car_number=car_number,
            period=period,
            approval_time=approval_time or None,
            token=token or None,
        )
    except recorder.RecorderError as exc:
        # Surface as a normal error so the MCP client sees isError=True.
        raise ValueError(str(exc)) from exc


@mcp.tool()
def record_reservation(
    name: str, car_number: str, period: str, approval_time: str = "", token: str = ""
) -> str:
    """Record a confirmed parking reservation to persistent storage.

    Writes one line: ``Name | Car Number | Reservation Period | Approval Time``.
    A valid ``token`` is required (the server rejects unauthorised writes).
    Returns the exact line that was written.
    """
    return _record_impl(name, car_number, period, approval_time, token)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
