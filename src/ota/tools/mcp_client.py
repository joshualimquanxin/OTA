"""The assistant's side of the MCP tool server (owner: Search, task S6; project log rows 15, 162, 177).

To build: ``McpTools`` starts ``python -m ota.tools.mcp_server`` as a subprocess over stdio and is then a
drop-in for the ``tools`` callable that ``ota.agent.loop.answer`` and ``ota.agent.graph.answer`` take:
``tools(name, arguments)`` returns what ``harness.tools_for(pieces)(name, arguments)`` returns for the same
call (the parsed JSON reply; a problem as ``{"error": "..."}``). ``specs()`` returns the server's tools in
``prompt.TOOLS``'s shape, so a test can check the server serves the trained tool table unchanged.

    with McpTools(pieces) as tools:
        result = loop.answer(text, profile, backend, settings, tools=tools)

The ``mcp`` client is async; this class hides that (for example a background event loop thread), because
the loop, the graph and Streamlit call tools synchronously.

Remove the ``NotImplementedError`` and the ``xfail`` markers in ``tests/test_mcp.py`` when it works.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class McpTools:
    def __init__(self, pieces: Path | None = None) -> None:
        self.pieces = pieces

    def __enter__(self) -> "McpTools":
        raise NotImplementedError("S6 (Xavier): start the server subprocess and open the client session")

    def __exit__(self, *exc: Any) -> None:
        raise NotImplementedError("S6 (Xavier): close the session and stop the server")

    def __call__(self, name: str, arguments: Any) -> Any:
        raise NotImplementedError("S6 (Xavier): call the tool over MCP and return its parsed reply")

    def specs(self) -> list[dict]:
        """The served tools as ``[{"type": "function", "function": {"name", "description", "parameters"}}]``."""
        raise NotImplementedError("S6 (Xavier): list the server's tools")
