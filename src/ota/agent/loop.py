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

``revise`` continues a finished conversation with one more user message (E7's critic, project log row
139) and runs the same loop with budgets of its own.

``route`` is E6's other design, deterministic routing (project log row 151): code makes the calls the
training data opens with, and the model only answers, in one turn or two if it asks for a tool. E4's whole-chapter
row (row 169) gives it ``search_reply``, which the code's search returns instead of a live search.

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
ROUTER = "router"    # the trace's agent for the calls routing's code makes (docs/INTERFACES.md, "Tool-call log")
ROUTED_TURNS = 2     # routing's model turns: the answer, or a tool call and then the answer (design section 6.3)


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


@dataclass
class _Round:
    """What one stretch of model turns adds to a conversation: ``answer``'s whole loop, or ``revise``'s."""
    final: str | None = None
    steps: int = 0
    retrieval_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float | None = None
    gen_s: float | None = None
    truncated: bool = False
    budget_exhausted: bool = False


def _turns(messages: list[dict], text: str, profile: dict | None, backend: ChatBackend,
           tools: Callable[[str, Any], Any], *, max_steps: int, max_retrieval_calls: int,
           retrieved_ids: list[str], trace: list[dict], first_step: int = 0) -> _Round:
    """Model turns and tool calls until the model answers or a budget runs out. ``messages``,
    ``retrieved_ids`` and ``trace`` grow in place; trace lines are numbered from ``first_step`` + 1."""
    done = _Round()
    while done.steps < max_steps:
        asked = time.perf_counter()
        turn = backend.complete(messages)
        turn_ms = _ms(time.perf_counter() - asked)
        done.steps += 1
        step = first_step + done.steps
        done.prompt_tokens += turn.prompt_tokens or 0
        done.completion_tokens += turn.completion_tokens or 0
        if done.steps == 1:
            done.ttft_s = turn.ttft_s
        if turn.gen_s is not None:
            done.gen_s = (done.gen_s or 0.0) + turn.gen_s
        done.truncated = done.truncated or turn.truncated

        if not turn.tool_calls:
            done.final = turn.text
            messages.append({"role": "assistant", "content": done.final})
            trace.append(_line(step, tool=None, args=None, ok=True, error=None, latency_ms=turn_ms,
                               result=done.final[:RESULT_CHARS]))
            break

        # Only the searches that would run: a broken call is never run, so it can't use the budget.
        searches = sum(1 for call in turn.tool_calls if call.name == SEARCH and not call.error)
        if done.retrieval_calls + searches > max_retrieval_calls:
            done.budget_exhausted = True
            done.final = turn.text or None
            error = f"retrieval budget exhausted: a {_ordinal(done.retrieval_calls + searches)} {SEARCH} call"
            trace.append(_line(step, tool=None, args=None, ok=False, error=error, latency_ms=turn_ms,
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
                    done.retrieval_calls += 1
            ok = not (isinstance(result, dict) and "error" in result)
            if ok and call.name == SEARCH:
                _add_new_ids(retrieved_ids, result)
            messages.append({"role": "tool", "name": call.name or UNKNOWN, "content": prompt.tool_result(result)})
            trace.append(_line(step, tool=call.name or UNKNOWN, args=args, ok=ok,
                               error=None if ok else str(result["error"]), latency_ms=call_ms,
                               result=short_result(call.name, result)))
        if done.steps == max_steps:
            done.budget_exhausted = True
    return done


def answer(text: str, profile: dict | None, backend: ChatBackend, settings: Settings, *,
           tools: Callable[[str, Any], Any] = run_tool) -> Result:
    """Answer one message: model turns and tool calls until the model answers or a budget runs out."""
    started = time.perf_counter()
    user = prompt.user_message(text, profile or None, settings.names)
    messages = copy.deepcopy(settings.system_messages) + [{"role": "user", "content": user}]
    trace: list[dict] = []
    retrieved_ids: list[str] = []
    done = _turns(messages, text, profile, backend, tools, max_steps=settings.max_steps,
                  max_retrieval_calls=settings.max_retrieval_calls, retrieved_ids=retrieved_ids, trace=trace)
    parsed = checks.parse_answer(done.final)
    return Result(
        messages=messages, text=done.final, answer=parsed, model_triage=parsed["triage"] if parsed else None,
        steps=done.steps, retrieval_calls=done.retrieval_calls, budget_exhausted=done.budget_exhausted,
        retrieved_ids=retrieved_ids, prompt_tokens=done.prompt_tokens, completion_tokens=done.completion_tokens,
        latency_s=time.perf_counter() - started, ttft_s=done.ttft_s,
        gen_tokens_per_s=done.completion_tokens / done.gen_s if done.gen_s else None,
        truncated=done.truncated, trace=trace,
    )


def routed_calls(text: str, *, red: bool, country_code: str | None) -> list[ToolCall]:
    """The calls routing's code makes, in the order the training data's first turn makes them: the emergency
    numbers when the router says red flag and the country is known, then a search on the message as typed."""
    calls = [ToolCall(CONTACTS, {"country_code": country_code})] if red and country_code else []
    search = {"query": text, "k": 3, **({"country": country_code} if country_code else {})}
    return calls + [ToolCall(SEARCH, search)]


def route(text: str, profile: dict | None, backend: ChatBackend, settings: Settings, *, red: bool,
          country_code: str | None, tools: Callable[[str, Any], Any] = run_tool,
          search_reply: list[dict] | None = None) -> Result:
    """Answer one message by deterministic routing (E6, project log row 151).

    Code makes ``routed_calls`` before the model's first turn and puts them in the conversation as the training
    data does: one assistant turn with no text and the calls, then one tool reply each. The model then answers;
    if it asks for a tool instead, the call runs and it gets one more turn (``ROUTED_TURNS``), searching within
    what is left of ``max_retrieval_calls`` after the code's search. The code's calls are trace lines at step 0
    under agent ``router`` and count as searches but not as model turns. Emergency numbers still come only for a
    country the person gave (``_run_tool``).

    ``search_reply`` (E4's whole-chapter row, project log row 169), when given, is what the code's search returns:
    the call in the conversation stays the same, words and all, and only its reply differs. The model's own
    searches on a second turn are live as always.
    """
    started = time.perf_counter()
    user = prompt.user_message(text, profile or None, settings.names)
    messages = copy.deepcopy(settings.system_messages) + [{"role": "user", "content": user}]
    trace: list[dict] = []
    retrieved_ids: list[str] = []
    calls = routed_calls(text, red=red, country_code=country_code)
    messages.append({"role": "assistant", "content": "",
                     "tool_calls": [prompt.tool_call(call.name, call.arguments) for call in calls]})
    for call in calls:
        called = time.perf_counter()
        if call.name == SEARCH and search_reply is not None:
            result = copy.deepcopy(search_reply)
        else:
            result = _run_tool(call, text, profile, tools)
        call_ms = _ms(time.perf_counter() - called)
        ok = not (isinstance(result, dict) and "error" in result)
        if ok and call.name == SEARCH:
            _add_new_ids(retrieved_ids, result)
        messages.append({"role": "tool", "name": call.name, "content": prompt.tool_result(result)})
        trace.append({**_line(0, tool=call.name, args=call.arguments, ok=ok, error=None if ok else str(result["error"]),
                              latency_ms=call_ms, result=short_result(call.name, result)), "agent": ROUTER})
    done = _turns(messages, text, profile, backend, tools, max_steps=min(ROUTED_TURNS, settings.max_steps),
                  max_retrieval_calls=max(settings.max_retrieval_calls - 1, 0), retrieved_ids=retrieved_ids,
                  trace=trace)
    parsed = checks.parse_answer(done.final)
    return Result(
        messages=messages, text=done.final, answer=parsed, model_triage=parsed["triage"] if parsed else None,
        steps=done.steps, retrieval_calls=done.retrieval_calls + 1, budget_exhausted=done.budget_exhausted,
        retrieved_ids=retrieved_ids, prompt_tokens=done.prompt_tokens, completion_tokens=done.completion_tokens,
        latency_s=time.perf_counter() - started, ttft_s=done.ttft_s,
        gen_tokens_per_s=done.completion_tokens / done.gen_s if done.gen_s else None,
        truncated=done.truncated, trace=trace,
    )


def revise(result: Result, note: str, backend: ChatBackend, settings: Settings, *, text: str,
           profile: dict | None, tools: Callable[[str, Any], Any] = run_tool, max_steps: int = 2,
           max_retrieval_calls: int = 1) -> Result:
    """One more go at an answer (E7's critic, project log row 139).

    ``note`` goes in as a user message after ``result``'s conversation, and the same loop runs again
    with at most ``max_steps`` model turns and ``max_retrieval_calls`` searches of its own. ``text`` and
    ``profile`` are the first message's, so a country the person never gave still gets no emergency
    numbers. ``settings`` is the first round's; the revision's budgets are its own arguments.

    The Result returned is both rounds together: the conversation continued; the text, answer and
    model_triage of the revision; turns, searches, tokens and time summed; the pieces of both rounds,
    first appearance only, since a piece the first round retrieved is still a fair citation; the trace
    with the revision's lines numbered on from the first round's; ``ttft_s`` from the first round and
    ``budget_exhausted`` from the revision. ``result`` itself isn't changed.
    """
    started = time.perf_counter()
    messages = copy.deepcopy(result.messages) + [{"role": "user", "content": note}]
    trace = copy.deepcopy(result.trace)
    retrieved_ids = list(result.retrieved_ids)
    done = _turns(messages, text, profile, backend, tools, max_steps=max_steps,
                  max_retrieval_calls=max_retrieval_calls, retrieved_ids=retrieved_ids, trace=trace,
                  first_step=result.steps)
    parsed = checks.parse_answer(done.final)
    completion_tokens = result.completion_tokens + done.completion_tokens
    first_gen_s = result.completion_tokens / result.gen_tokens_per_s if result.gen_tokens_per_s else None
    gen_s = None if first_gen_s is None and done.gen_s is None else (first_gen_s or 0.0) + (done.gen_s or 0.0)
    return Result(
        messages=messages, text=done.final, answer=parsed, model_triage=parsed["triage"] if parsed else None,
        steps=result.steps + done.steps, retrieval_calls=result.retrieval_calls + done.retrieval_calls,
        budget_exhausted=done.budget_exhausted, retrieved_ids=retrieved_ids,
        prompt_tokens=result.prompt_tokens + done.prompt_tokens, completion_tokens=completion_tokens,
        latency_s=result.latency_s + (time.perf_counter() - started), ttft_s=result.ttft_s,
        gen_tokens_per_s=completion_tokens / gen_s if gen_s else None,
        truncated=result.truncated or done.truncated, trace=trace,
    )
