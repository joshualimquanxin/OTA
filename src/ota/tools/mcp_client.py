"""The assistant's side of the MCP tool server (owner: Search, task S6; project log rows 15, 162, 177).

``McpTools`` starts ``python -m ota.tools.mcp_server`` as a subprocess over stdio and is then a
drop-in for the ``tools`` callable that ``ota.agent.loop.answer`` and ``ota.agent.graph.answer`` take:
``tools(name, arguments)`` returns what ``harness.tools_for(pieces)(name, arguments)`` returns for the
same call (the parsed JSON reply; a problem as ``{"error": "..."}``). ``specs()`` returns the server's
tools in ``prompt.TOOLS``'s shape, so a test can check the server serves the trained tool table unchanged.

    with McpTools(pieces) as tools:
        result = loop.answer(text, profile, backend, settings, tools=tools)

The ``mcp`` client is async; this class hides that with a background event loop thread, because the
loop, the graph and Streamlit call tools synchronously. One long-lived coroutine owns the subprocess
and the session, so the session's task groups are entered and left in the same task; calls are handed
to it through a queue and the caller waits on a plain future.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

START_TIMEOUT_S = 180  # the first start loads the embedder and the index
CALL_TIMEOUT_S = 300


def _reply(result: Any) -> Any:
    """A ``CallToolResult`` as the model reads it: the JSON in its text content."""
    for content in getattr(result, "content", None) or []:
        text = getattr(content, "text", None)
        if text is not None:
            try:
                return json.loads(text)
            except ValueError:
                return {"error": text}
    return {"error": "the MCP tool server returned no text"}


def server_parameters(pieces: Path | None) -> StdioServerParameters:
    """How to start the server: this Python, with this process's settings. Without ``env`` the ``mcp`` library
    passes only a few (on Linux HOME, LOGNAME, PATH, SHELL, TERM, USER), and the phone's server then lost
    PYTHONPATH, OTA_EMBEDDER, HF_HUB_OFFLINE and LD_PRELOAD and died with ``No module named ota``
    (project log row 186)."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "ota.tools.mcp_server"] + (["--pieces", str(pieces.resolve())] if pieces else []),
        env=dict(os.environ),
    )


class McpTools:
    def __init__(self, pieces: Path | None = None) -> None:
        self.pieces = Path(pieces) if pieces is not None else None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._queue: asyncio.Queue | None = None
        self._serve_future: concurrent.futures.Future | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._specs: list[dict] = []

    def __enter__(self) -> "McpTools":
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="ota-mcp", daemon=True)
        self._thread.start()
        self._serve_future = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        if not self._ready.wait(timeout=START_TIMEOUT_S):
            self._stop()
            raise RuntimeError(f"the MCP tool server didn't start within {START_TIMEOUT_S} s")
        if self._error is not None:
            self._stop()
            raise RuntimeError(f"the MCP tool server couldn't start: {self._error}") from self._error
        return self

    async def _serve(self) -> None:
        """Open the subprocess and the session once, then answer queued calls until told to stop."""
        self._queue = asyncio.Queue()
        try:
            async with stdio_client(server_parameters(self.pieces)) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._specs = [
                        {"type": "function", "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        }}
                        for tool in (await session.list_tools()).tools
                    ]
                    self._ready.set()
                    while (request := await self._queue.get()) is not None:
                        name, arguments, future = request
                        try:
                            future.set_result(_reply(await session.call_tool(name, arguments)))
                        except BaseException as err:  # the caller gets it as an {"error": ...}
                            future.set_exception(err)
        except BaseException as err:  # a failed start, or the subprocess died
            self._error = err
        finally:
            self._ready.set()

    def __call__(self, name: str, arguments: Any) -> Any:
        if not isinstance(arguments, dict):
            from ota.tools.registry import run_tool  # the same argument error, without a round trip

            return run_tool(name, arguments)
        if self._queue is None or self._loop is None:
            return {"error": "the MCP tool server isn't running"}
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, arguments, future))
        try:
            return future.result(timeout=CALL_TIMEOUT_S)
        except BaseException as err:
            return {"error": f"the MCP tool server failed: {type(err).__name__}: {err}"}

    def specs(self) -> list[dict]:
        """The served tools as ``[{"type": "function", "function": {"name", "description", "parameters"}}]``."""
        return copy.deepcopy(self._specs)

    def __exit__(self, *exc: Any) -> None:
        if self._loop is not None and self._queue is not None:
            try:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
            except RuntimeError:
                pass
        self._stop()

    def _stop(self) -> None:
        if self._serve_future is not None:
            try:
                self._serve_future.result(timeout=10)
            except BaseException:
                self._serve_future.cancel()
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=10)
        if self._loop is not None:
            self._loop.close()
        self._loop = self._thread = self._queue = self._serve_future = None
