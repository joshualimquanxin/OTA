"""The model behind the assistant loop: one turn at a time, and a scripted stand-in for tests (owner: M).

The loop asks a backend for one model turn (``complete``) and gets back a ``Turn``: what the
model wrote, the tool calls it asked for, and its token counts and timings. This file holds
that shared shape, the reader for Qwen3's ``<tool_call>`` blocks and ``FakeBackend``, which
plays a fixed script so the tests of everything above it need no model. The Hugging Face and
Ollama backends live here too; they arrive in the next two tasks.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Protocol

from ota.agent import prompt


class BackendError(RuntimeError):
    """A model backend that can't run; the message says what to do."""


@dataclass
class ToolCall:
    name: str | None          # None when the block's JSON gave no readable name
    arguments: dict | None    # None when the block was broken
    error: str | None = None  # why it couldn't be read; None for a good call
    raw: str = ""             # the block's text, for the trace


@dataclass
class Turn:
    text: str                 # what the model wrote outside <tool_call> blocks (the answer when there are no calls), stripped
    raw_text: str             # exactly what the model wrote, up to and excluding <|im_end|>
    tool_calls: list[ToolCall]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None     # time to read the prompt (Ollama's prompt_eval_duration); None on HF
    gen_s: float | None = None      # time spent writing the answer (Ollama's eval_duration; HF: wall time of generate)
    truncated: bool = False         # Ollama: the prompt filled num_ctx, so its start was cut


class ChatBackend(Protocol):
    def complete(self, messages: list[dict]) -> Turn: ...

    def describe(self) -> dict[str, str]: ...   # key: value lines for env.txt


TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
NAME_IN_TEXT = re.compile(r'"name"\s*:\s*"([^"]+)"')
THINK_BLOCK = re.compile(r"\A\s*<think>.*?</think>", re.S)
OPENER = "<tool_call>"


def _read_block(raw: str) -> ToolCall:
    """One block's text as a call: a good one, or a broken one that says why."""
    found = NAME_IN_TEXT.search(raw)
    guess = found.group(1) if found else None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as problem:
        message = " ".join(str(problem).split())
        return ToolCall(guess, None, f"the tool call isn't valid JSON: {message}", raw)
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name:
        return ToolCall(guess, None, "the tool call has no name", raw)
    arguments = data.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = None
    if not isinstance(arguments, dict):
        return ToolCall(name, None, "the tool call has no arguments object", raw)
    return ToolCall(name, arguments, None, raw)


def parse_tool_calls(raw_text: str) -> tuple[str, list[ToolCall]]:
    """Split what the model wrote into its text and its tool calls, in the order written.

    The text is everything outside the ``<tool_call>`` blocks, minus a leading ``<think>`` block,
    stripped. A block that can't be read comes back as a broken call, not an exception; so does an
    opening tag with no closing one (the model ran out of tokens).
    """
    calls = [_read_block(match.group(1)) for match in TOOL_CALL.finditer(raw_text)]
    text = TOOL_CALL.sub("", raw_text)
    if OPENER in text:
        text, _, rest = text.partition(OPENER)
        found = NAME_IN_TEXT.search(rest)
        calls.append(ToolCall(found.group(1) if found else None, None, "the tool call was cut off", rest.strip()))
    return THINK_BLOCK.sub("", text).strip(), calls


CANNED_ANSWER = prompt.answer_text({
    "triage": "ROUTINE", "steps": ["Rest and drink water."], "warnings": [], "citations": [],
    "evacuate": {"recommended": False, "reason": "No danger signs."}, "casualty_report": None,
})


def _canned_answer(chunk_id: str | None) -> str:
    answer = json.loads(CANNED_ANSWER)
    answer["citations"] = [chunk_id] if chunk_id else []
    return prompt.answer_text(answer)


def _first_chunk_id(content: str) -> str | None:
    try:
        pieces = json.loads(content)
    except json.JSONDecodeError:
        return None
    if isinstance(pieces, list) and pieces and isinstance(pieces[0], dict):
        return pieces[0].get("chunk_id")
    return None


class FakeBackend:
    """Plays a script of turns, or by default searches once and then answers, for every item."""

    def __init__(self, turns: list[Turn] | None = None) -> None:
        self.turns = None if turns is None else list(turns)
        self.seen: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> Turn:
        self.seen.append(copy.deepcopy(messages))
        if self.turns is not None:
            if not self.turns:
                raise BackendError("the fake backend's script ran out")
            return self.turns.pop(0)
        last = messages[-1] if messages else {}
        if last.get("role") == "tool" and last.get("name") == "search_manuals":
            text = _canned_answer(_first_chunk_id(last.get("content", "")))
            return Turn(text=text, raw_text=text, tool_calls=[], prompt_tokens=100, completion_tokens=20)
        users = [m["content"] for m in messages if m.get("role") == "user"]
        question = users[-1].splitlines()[-1][:60] if users and users[-1].strip() else ""
        call = ToolCall("search_manuals", {"query": question, "k": 3})
        return Turn(text="", raw_text="", tool_calls=[call], prompt_tokens=100, completion_tokens=20)

    def describe(self) -> dict[str, str]:
        return {"model": "fake"}
