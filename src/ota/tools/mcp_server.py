"""The field tools and the manuals search as an MCP server (owner: Search, task S6; project log rows 15, 162, 177).

To build: an MCP server (the ``mcp`` package, pinned in requirements.txt) that runs over stdio, fully
offline, and serves the seven tools of ``ota.agent.prompt.TOOLS`` exactly as the model was trained on
them: the same names, descriptions and input schemas (the tool table is fixed, docs/INTERFACES.md).
Every call goes through ``ota.eval.harness.tools_for(pieces)``, so arguments are checked the same way and
a problem comes back as ``{"error": "..."}``, never as an exception. ``search_manuals`` searches the
pieces file given with ``--pieces`` (default: the one the harness uses), and the server loads the
embedder and the index once, at start, not per call.

Run it:  python -m ota.tools.mcp_server [--pieces data/processed/chunks_400.jsonl]

The client side is ``ota.tools.mcp_client``. ``tests/test_mcp.py`` checks both against ``run_tool``.
Remove the ``NotImplementedError`` and the ``xfail`` markers in that test file when it works.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence


def build(pieces: Path | None = None) -> Any:
    """The MCP server object with the seven tools registered, not yet running."""
    raise NotImplementedError("S6 (Xavier): register prompt.TOOLS on an MCP server")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``--pieces``, build the server and run it over stdio until the client closes it."""
    raise NotImplementedError("S6 (Xavier): run the server over stdio")


if __name__ == "__main__":
    sys.exit(main())
