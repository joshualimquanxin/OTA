"""The field tools and the manuals search as an MCP server (owner: Search, task S6; project log rows 15, 162, 177).

The server runs over stdio, fully offline, and serves the seven tools of ``ota.agent.prompt.TOOLS``
exactly as the model was trained on them: the same names, descriptions and input schemas (the tool
table is fixed, docs/INTERFACES.md). Every call goes through ``ota.eval.harness.tools_for(pieces)``,
so arguments are checked the same way and a problem comes back as ``{"error": "..."}``, never as an
exception. ``search_manuals`` searches the pieces file given with ``--pieces`` (default: the one the
harness uses). When that file is on the laptop the server loads the embedder and the index once, at
start, not per call; without it the field tools still work and a search returns its usual error, so a
fresh clone can run the non-search tests.

Run it:  python -m ota.tools.mcp_server [--pieces data/processed/chunks_400.jsonl]

The client side is ``ota.tools.mcp_client``. ``tests/test_mcp.py`` checks both against ``run_tool``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from ota.agent import prompt
from ota.eval import harness

NAME = "ota-tools"
VERSION = "1.0"
WARM_UP = {"user_message": "snake bite first aid"}


def _pieces_path(pieces: Path | None) -> Path | None:
    """The pieces file to search: the one given, else the harness's, else None when neither is here."""
    if pieces is not None:
        return Path(pieces)
    try:
        return harness.pieces_file()
    except harness.HarnessError:
        return None


def _served_tools() -> list[dict]:
    """The tool table as the model was trained on it, without the outer ``{"type": "function"}``."""
    return [tool["function"] for tool in prompt.TOOLS]


def build(pieces: Path | None = None) -> Server:
    """The MCP server object with the seven tools registered, not yet running."""
    path = _pieces_path(pieces)
    tools = harness.tools_for(path)  # None: search_manuals falls back to its own default file
    if path is not None:
        harness.warm_up(tools, WARM_UP)  # loads the embedder and the index once, at start

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=spec["name"], description=spec["description"], input_schema=spec["parameters"])
            for spec in _served_tools()
        ])

    async def call_tool(ctx: Any, params: Any) -> types.CallToolResult:
        try:
            result = tools(params.name, params.arguments or {})
        except Exception as err:  # the model gets a sentence, never a stack trace
            result = {"error": f"{params.name} failed: {type(err).__name__}: {err}"}
        return types.CallToolResult(content=[
            types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))
        ])

    return Server(NAME, version=VERSION, on_list_tools=list_tools, on_call_tool=call_tool)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``--pieces``, build the server and run it over stdio until the client closes it."""
    parser = argparse.ArgumentParser(prog="python -m ota.tools.mcp_server",
                                     description="Serve OTA's seven field tools over MCP stdio, offline.")
    parser.add_argument("--pieces", type=Path, default=None,
                        help="the pieces file search_manuals reads (default: the one the eval harness uses)")
    args = parser.parse_args(argv)
    try:
        server = build(args.pieces)
    except Exception as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    async def serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
