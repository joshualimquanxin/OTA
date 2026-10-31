"""The assistant: a ReAct loop over the tool table, with the step and search budgets (owner: M).

``answer`` opens the conversation with the system messages and the user's message (the
trip-details line, then what they typed), then asks the backend for one model turn at a time.
Each tool call in a turn is run through the tool registry and its reply added as a ``role: tool``
message, in the shapes the training data uses; a turn with no tool calls is the answer. A guessed
country gets no emergency numbers (``_run_tool``), though the trace keeps what the model asked. The loop
also stops when the model has used ``max_steps`` turns, or when a turn's searches would take it
past ``max_retrieval_calls``: that turn's calls are not run and the turn isn't added to the
conversation, only to the trace. Every step leaves one trace line (docs/INTERFACES.md,
"Tool-call log"); the harness adds ``run_id`` and ``item_id``.

Nothing the model or a tool returns makes the loop raise: a broken tool call or a tool's error
goes back to the model as ``{"error": ...}``, so it can try again. Only a ``BackendError`` (a model
that can't run) comes through.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from ota.agent import country, prompt
from ota.agent.backends import ChatBackend, ToolCall
from ota.eval import checks
from ota.tools.registry import run_tool

SEARCH = "search_manuals"
CONTACTS = "emergency_contacts"
RESULT_CHARS = 400   # a trace line's result, and a broken call's text in its args, are cut to this
UNKNOWN = "unknown"  # the tool name of a broken call whose name couldn't be read


@dataclass
class Settings:
    system_messages: list[dict]          # prompt.system_messages(style)
    max_steps: int = 6                   # model turns per answer
    max_retrieval_calls: int = 3         # search_manuals calls per answer
    names: dict[str, str] | None = None  # extra country names for the trip line


@dataclass
class Result:
    messages: list[dict]                 # the whole conversation, training shapes
    text: str | None                     # the final text, None when no turn answered
    answer: dict | None                  # checks.parse_answer(text)
    model_triage: str | None
    steps: int                           # model turns made
    retrieval_calls: int                 # search_manuals calls that ran (ok or not)
    budget_exhausted: bool
    retrieved_ids: list[str]             # chunk_ids returned by every search that worked, first appearance only, in order
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    ttft_s: float | None                 # the first turn's
    gen_tokens_per_s: float | None       # completion tokens / total gen_s, when the backend gives gen_s
    truncated: bool                      # any turn truncated
    trace: list[dict]                    # step, agent, tool, args, ok, error, latency_ms, result (the harness adds run_id, item_id)


def short_result(name: str | None, value: Any) -> str:
    """What a tool returned, as a trace line's result: at most 400 characters."""
    if isinstance(value, dict) and "error" in value:
        text = str(value["error"])
    elif name == SEARCH and isinstance(value, list):
        ids = [str(piece.get("chunk_id")) for piece in value if isinstance(piece, dict)]
        text = ("no pieces" if not ids else f"1 piece: {ids[0]}" if len(ids) == 1
                else f"{len(ids)} pieces: {', '.join(ids)}")
    elif name == "emergency_contacts" and isinstance(value, dict) and isinstance(value.get("numbers"), list):
        text = ", ".join(f"{entry.get('number')} ({entry.get('service')})"
                         for entry in value["numbers"] if isinstance(entry, dict))
    else:
        text = json.dumps(value, ensure_ascii=False)
    return text[:RESULT_CHARS]


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _line(step: int, *, tool: str | None, args: dict | None, ok: bool, error: str | None,
          latency_ms: int, result: str) -> dict:
    return {"step": step, "agent": "assistant", "tool": tool, "args": args, "ok": ok, "error": error,
            "latency_ms": latency_ms, "result": result}


def _add_new_ids(retrieved_ids: list[str], pieces: Any) -> None:
    """Add the chunk_ids of a search's pieces that aren't in the list yet, in the order returned."""
    for piece in pieces if isinstance(pieces, list) else []:
        chunk_id = piece.get("chunk_id") if isinstance(piece, dict) else None
        if chunk_id and chunk_id not in retrieved_ids:
            retrieved_ids.append(chunk_id)


def _run_tool(call: ToolCall, text: str, profile: dict | None, tools: Callable[[str, Any], Any]) -> Any:
    """Run a good call. Emergency numbers come only for a country the person gave (ota.agent.country);
    a code we hold no numbers for goes through, for the tool's own error."""
    arguments = call.arguments
    asked = arguments.get("country_code") if call.name == CONTACTS and isinstance(arguments, dict) else None
    if isinstance(asked, str) and asked in prompt.COUNTRIES:
        code = country.backed_code(asked, text, profile)
        if code is None:
            return {"error": prompt.NO_COUNTRY}
        arguments = {**arguments, "country_code": code}
    return tools(call.name, arguments)


def answer(text: str, profile: dict | None, backend: ChatBackend, settings: Settings, *,
           tools: Callable[[str, Any], Any] = run_tool) -> Result:
    """Answer one message: model turns and tool calls until the model answers or a budget runs out."""
    started = time.perf_counter()
    user = prompt.user_message(text, profile or None, settings.names)
    messages = copy.deepcopy(settings.system_messages) + [{"role": "user", "content": user}]
    trace: list[dict] = []
    retrieved_ids: list[str] = []
    steps = retrieval_calls = prompt_tokens = completion_tokens = 0
    ttft_s: float | None = None
    gen_s: float | None = None
    truncated = budget_exhausted = False
    final: str | None = None

    while steps < settings.max_steps:
        asked = time.perf_counter()
        turn = backend.complete(messages)
        turn_ms = _ms(time.perf_counter() - asked)
        steps += 1
        prompt_tokens += turn.prompt_tokens or 0
        completion_tokens += turn.completion_tokens or 0
        if steps == 1:
            ttft_s = turn.ttft_s
        if turn.gen_s is not None:
            gen_s = (gen_s or 0.0) + turn.gen_s
        truncated = truncated or turn.truncated

        if not turn.tool_calls:
            final = turn.text
            messages.append({"role": "assistant", "content": final})
            trace.append(_line(steps, tool=None, args=None, ok=True, error=None, latency_ms=turn_ms,
                               result=final[:RESULT_CHARS]))
            break

        # Only the searches that would run: a broken call is never run, so it can't use the budget.
        searches = sum(1 for call in turn.tool_calls if call.name == SEARCH and not call.error)
        if retrieval_calls + searches > settings.max_retrieval_calls:
            budget_exhausted = True
            final = turn.text or None
            error = f"retrieval budget exhausted: a {_ordinal(retrieval_calls + searches)} {SEARCH} call"
            trace.append(_line(steps, tool=None, args=None, ok=False, error=error, latency_ms=turn_ms,
                               result=turn.text[:RESULT_CHARS]))
            break

        messages.append({"role": "assistant", "content": turn.text,
                         "tool_calls": [prompt.tool_call(call.name or UNKNOWN, call.arguments or {})
                                        for call in turn.tool_calls]})
        for call in turn.tool_calls:
            if call.error:
                result, args, call_ms = {"error": call.error}, {"raw": call.raw[:RESULT_CHARS]}, 0
            else:
                called = time.perf_counter()
                result = _run_tool(call, text, profile, tools)
                call_ms = _ms(time.perf_counter() - called)
                args = call.arguments
                if call.name == SEARCH:
                    retrieval_calls += 1
            ok = not (isinstance(result, dict) and "error" in result)
            if ok and call.name == SEARCH:
                _add_new_ids(retrieved_ids, result)
            messages.append({"role": "tool", "name": call.name or UNKNOWN, "content": prompt.tool_result(result)})
            trace.append(_line(steps, tool=call.name or UNKNOWN, args=args, ok=ok,
                               error=None if ok else str(result["error"]), latency_ms=call_ms,
                               result=short_result(call.name, result)))
        if steps == settings.max_steps:
            budget_exhausted = True

    parsed = checks.parse_answer(final)
    return Result(
        messages=messages, text=final, answer=parsed, model_triage=parsed["triage"] if parsed else None,
        steps=steps, retrieval_calls=retrieval_calls, budget_exhausted=budget_exhausted,
        retrieved_ids=retrieved_ids, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        latency_s=time.perf_counter() - started, ttft_s=ttft_s,
        gen_tokens_per_s=completion_tokens / gen_s if gen_s else None,
        truncated=truncated, trace=trace,
    )
