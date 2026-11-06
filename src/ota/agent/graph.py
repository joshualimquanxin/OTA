"""The assistant as a LangGraph graph (owner: Tools & app, task T7; project log rows 15, 162, 177).

To build: ``answer`` must do exactly what ``ota.agent.loop.answer`` does, as a LangGraph ``StateGraph``:
a "model" node asks the backend for one turn; a "tools" node runs that turn's tool calls through
``tools`` and adds each reply as a ``role: tool`` message; a conditional edge goes back to "model"
after tools, or ends when the turn had no tool calls or a budget ran out (``settings.max_steps``
model turns, ``settings.max_retrieval_calls`` searches). It returns the same ``loop.Result``,
with the same messages, answer, budgets and trace lines (docs/INTERFACES.md, "Tool-call log").

Same results means every number in the report still describes the app when the app runs on the graph.
``tests/test_graph.py`` checks it on scripted conversations and, when the run folder is on your laptop,
on all 117 core_qa conversations of the shipped model. Reuse ``loop``'s helpers (``_run_tool``,
``_line``, ``short_result``, ``_add_new_ids``) rather than rewriting them.

``tools`` is any callable ``tools(name, arguments) -> reply``: ``harness.tools_for(pieces)`` in-process,
or the MCP client (``ota.tools.mcp_client.McpTools``, task S6). The graph doesn't care which.

Remove the ``NotImplementedError`` and the ``xfail`` markers in ``tests/test_graph.py`` when it works.
"""

from __future__ import annotations

from typing import Any, Callable

from ota.agent import loop
from ota.agent.backends import ChatBackend
from ota.tools.registry import run_tool


def build(backend: ChatBackend, settings: loop.Settings, tools: Callable[[str, Any], Any] = run_tool):
    """The compiled LangGraph graph for one backend, its settings and its tools.

    Its picture (``build(...).get_graph().draw_mermaid()``) is the report's figure of the agent (task T8)."""
    raise NotImplementedError("T7 (Nixon): build the StateGraph")


def answer(text: str, profile: dict | None, backend: ChatBackend, settings: loop.Settings, *,
           tools: Callable[[str, Any], Any] = run_tool) -> loop.Result:
    """Answer one message through the graph; the same contract and result as ``loop.answer``."""
    raise NotImplementedError("T7 (Nixon): run the graph and return a loop.Result")
