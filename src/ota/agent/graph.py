"""The assistant as a LangGraph graph (owner: Tools & app, task T7; project log rows 15, 162, 177).

``answer`` does exactly what ``ota.agent.loop.answer`` does, as a LangGraph ``StateGraph``:
a "model" node asks the backend for one turn; a "tools" node runs that turn's tool calls through
``tools`` and adds each reply as a ``role: tool`` message; a conditional edge goes back to "model"
after tools, or ends when the turn had no tool calls or a budget ran out (``settings.max_steps``
model turns, ``settings.max_retrieval_calls`` searches). It returns the same ``loop.Result``,
with the same messages, answer, budgets and trace lines (docs/INTERFACES.md, "Tool-call log").

Same results means every number in the report still describes the app when the app runs on the graph.
``tests/test_graph.py`` checks it on scripted conversations, on randomly made ones, and, when the run folder
is on your laptop, on all 117 core_qa conversations of the shipped model. ``loop``'s helpers (``_run_tool``,
``_line``, ``short_result``, ``_add_new_ids``) do the work, so the two engines can't drift apart on how a
tool is run or a trace line is written.

How it maps onto the loop (``loop._turns``):

- ``model`` is one pass of the loop's ``while``: the turn, its tokens and timings, then one of three
  outcomes. No tool calls: the turn is the answer, so it is added and the graph ends. Its searches would
  break the search budget: the turn is only traced, not added, and the graph ends. Otherwise the turn is
  added with its calls and the graph goes to ``tools``.
- ``tools`` runs that turn's calls in order, exactly as the loop does, then ends if that was the last
  allowed turn (``max_steps``) or goes back to ``model``.
- The conversation is a plain list of dicts in the state, not LangGraph's ``add_messages``, which would
  turn the messages into LangChain objects and change what the model sees. Every node returns new lists,
  so nothing is changed behind LangGraph's back.

``tools`` is any callable ``tools(name, arguments) -> reply``: ``harness.tools_for(pieces)`` in-process,
or the MCP client (``ota.tools.mcp_client.McpTools``, task S6). The graph doesn't care which.

Only what ``langgraph`` 1.2.16 has is used (the laptop's pin; the phone has 1.2.20).
"""

from __future__ import annotations

import copy
import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ota.agent import loop, prompt
from ota.agent.backends import ChatBackend, Turn
from ota.eval import checks
from ota.tools.registry import run_tool

MODEL = "model"
TOOLS = "tools"


class State(TypedDict, total=False):
    """Everything one answer carries from node to node. The first five are the input."""

    text: str                       # what the person typed (the country check reads it)
    profile: dict | None            # the trip form (the country check reads it too)
    messages: list[dict]            # the conversation, in the training data's shapes
    retrieved_ids: list[str]        # chunk_ids of the searches that worked, first appearance only
    trace: list[dict]               # one line per step (docs/INTERFACES.md, "Tool-call log")
    turn: Turn | None               # the turn whose tool calls "tools" runs next
    final: str | None               # the answer's text, when a turn gave one
    steps: int                      # model turns made
    retrieval_calls: int            # searches run (ok or not)
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float | None            # the first turn's
    gen_s: float | None             # summed over the turns that report it
    truncated: bool
    budget_exhausted: bool
    done: bool                      # True once the graph should end


def _start(settings: loop.Settings) -> str:
    # The loop's ``while steps < max_steps`` lets no turn at all through when max_steps is 0.
    return MODEL if settings.max_steps > 0 else END


def _after(state: State) -> str:
    return END if state["done"] else TOOLS


def _after_tools(state: State) -> str:
    return END if state["done"] else MODEL


def build(backend: ChatBackend, settings: loop.Settings, tools: Callable[[str, Any], Any] = run_tool):
    """The compiled LangGraph graph for one backend, its settings and its tools.

    Its picture (``build(...).get_graph().draw_mermaid()``) is the report's figure of the agent (task T8)."""

    def model(state: State) -> dict:
        asked = time.perf_counter()
        turn = backend.complete(state["messages"])
        turn_ms = loop._ms(time.perf_counter() - asked)
        steps = state["steps"] + 1
        update: dict[str, Any] = {
            "steps": steps,
            "prompt_tokens": state["prompt_tokens"] + (turn.prompt_tokens or 0),
            "completion_tokens": state["completion_tokens"] + (turn.completion_tokens or 0),
            "truncated": state["truncated"] or turn.truncated,
            "turn": None,
        }
        if steps == 1:
            update["ttft_s"] = turn.ttft_s
        if turn.gen_s is not None:
            update["gen_s"] = (state["gen_s"] or 0.0) + turn.gen_s

        if not turn.tool_calls:  # the answer
            line = loop._line(steps, tool=None, args=None, ok=True, error=None, latency_ms=turn_ms,
                              result=turn.text[:loop.RESULT_CHARS])
            return {**update, "final": turn.text, "done": True,
                    "messages": state["messages"] + [{"role": "assistant", "content": turn.text}],
                    "trace": state["trace"] + [line]}

        # Only the searches that would run: a broken call is never run, so it can't use the budget.
        searches = sum(1 for call in turn.tool_calls if call.name == loop.SEARCH and not call.error)
        if state["retrieval_calls"] + searches > settings.max_retrieval_calls:  # traced, not added
            error = (f"retrieval budget exhausted: a {loop._ordinal(state['retrieval_calls'] + searches)} "
                     f"{loop.SEARCH} call")
            line = loop._line(steps, tool=None, args=None, ok=False, error=error, latency_ms=turn_ms,
                              result=turn.text[:loop.RESULT_CHARS])
            return {**update, "final": turn.text or None, "budget_exhausted": True, "done": True,
                    "trace": state["trace"] + [line]}

        calls = [prompt.tool_call(call.name or loop.UNKNOWN, call.arguments or {}) for call in turn.tool_calls]
        return {**update, "turn": turn, "done": False,
                "messages": state["messages"] + [{"role": "assistant", "content": turn.text, "tool_calls": calls}]}

    def run_tools(state: State) -> dict:
        turn = state["turn"]
        messages, trace = list(state["messages"]), list(state["trace"])
        retrieved_ids, retrieval_calls = list(state["retrieved_ids"]), state["retrieval_calls"]
        for call in turn.tool_calls:
            if call.error:
                result, args, call_ms = {"error": call.error}, {"raw": call.raw[:loop.RESULT_CHARS]}, 0
            else:
                called = time.perf_counter()
                result = loop._run_tool(call, state["text"], state["profile"], tools)
                call_ms = loop._ms(time.perf_counter() - called)
                args = call.arguments
                if call.name == loop.SEARCH:
                    retrieval_calls += 1
            ok = not (isinstance(result, dict) and "error" in result)
            if ok and call.name == loop.SEARCH:
                loop._add_new_ids(retrieved_ids, result)
            messages.append({"role": "tool", "name": call.name or loop.UNKNOWN,
                             "content": prompt.tool_result(result)})
            trace.append(loop._line(state["steps"], tool=call.name or loop.UNKNOWN, args=args, ok=ok,
                                    error=None if ok else str(result["error"]), latency_ms=call_ms,
                                    result=loop.short_result(call.name, result)))
        last = state["steps"] == settings.max_steps
        return {"messages": messages, "trace": trace, "retrieved_ids": retrieved_ids,
                "retrieval_calls": retrieval_calls, "turn": None, "done": last,
                "budget_exhausted": state["budget_exhausted"] or last}

    graph = StateGraph(State)
    graph.add_node(MODEL, model)
    graph.add_node(TOOLS, run_tools)
    graph.add_conditional_edges(START, lambda state: _start(settings), {MODEL: MODEL, END: END})
    graph.add_conditional_edges(MODEL, _after, {TOOLS: TOOLS, END: END})
    graph.add_conditional_edges(TOOLS, _after_tools, {MODEL: MODEL, END: END})
    return graph.compile()


def recursion_limit(settings: loop.Settings) -> int:
    """LangGraph counts each node run against this limit: a model turn and its tools are 2, so a full budget
    of ``max_steps`` turns needs 2 x ``max_steps``. A margin above that keeps LangGraph from ever stopping an
    answer the loop would have finished."""
    return 2 * settings.max_steps + 10


def answer(text: str, profile: dict | None, backend: ChatBackend, settings: loop.Settings, *,
           tools: Callable[[str, Any], Any] = run_tool) -> loop.Result:
    """Answer one message through the graph; the same contract and result as ``loop.answer``."""
    started = time.perf_counter()
    user = prompt.user_message(text, profile or None, settings.names)
    state: State = {
        "text": text, "profile": profile,
        "messages": copy.deepcopy(settings.system_messages) + [{"role": "user", "content": user}],
        "retrieved_ids": [], "trace": [], "turn": None, "final": None, "steps": 0, "retrieval_calls": 0,
        "prompt_tokens": 0, "completion_tokens": 0, "ttft_s": None, "gen_s": None, "truncated": False,
        "budget_exhausted": False, "done": False,
    }
    out = build(backend, settings, tools).invoke(state, {"recursion_limit": recursion_limit(settings)})
    parsed = checks.parse_answer(out["final"])
    return loop.Result(
        messages=out["messages"], text=out["final"], answer=parsed,
        model_triage=parsed["triage"] if parsed else None, steps=out["steps"],
        retrieval_calls=out["retrieval_calls"], budget_exhausted=out["budget_exhausted"],
        retrieved_ids=out["retrieved_ids"], prompt_tokens=out["prompt_tokens"],
        completion_tokens=out["completion_tokens"], latency_s=time.perf_counter() - started,
        ttft_s=out["ttft_s"], gen_tokens_per_s=out["completion_tokens"] / out["gen_s"] if out["gen_s"] else None,
        truncated=out["truncated"], trace=out["trace"],
    )
