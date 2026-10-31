"""SFT conversations: read and check them, then turn each assistant turn into a
training example with the model's thinking turned off (owner: M).

One conversation per line of a ``.jsonl`` file, in the usual Hugging Face chat form::

    {"id": "smoke-001", "tools": [<function schemas>], "messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "search_manuals", "arguments": {"query": "..."}}}]},
      {"role": "tool", "name": "search_manuals", "content": "<what the tool returned>"},
      {"role": "assistant", "content": "<the final answer>"}]}

Each assistant turn becomes its own example. The prompt is the conversation before
that turn, rendered by the chat template with ``enable_thinking=False``, so it ends
with the same empty think block the model sees when it answers with thinking off
(a template with no thinking mode has no block to end with).
The target is the turn itself, up to the end-of-turn token, and only the target
counts towards the loss. Rendering a whole conversation in one go would not do:
Qwen3's template drops the empty think block from earlier turns, so a tool-call
turn would be trained differently from how it is generated.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

ROLES = {"system", "user", "assistant", "tool"}
THINKING_OFF = "<think>\n\n</think>\n\n"  # what Qwen3's template puts before an answer with thinking off
EMPTY_THINK_BLOCK = re.compile(r"<think>\s*</think>\s*\Z")  # the same in any template: LFM3 writes <think></think>


class DataError(ValueError):
    """Training data that can't be used, saying which file, line and what's wrong."""


def _tool_call_problem(call: Any) -> str | None:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
        return "a tool call has no function name"
    if not isinstance(function.get("arguments"), dict):
        return "tool call arguments must be a JSON object"
    return None


def problem(record: Any) -> str | None:
    """What's wrong with one conversation, or None."""
    if not isinstance(record, dict):
        return "each line must be a JSON object"
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return "no messages"
    tools = record.get("tools")
    if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        return "tools must be a list of function schemas"

    previous: dict | None = None
    for number, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            return f"message {number} isn't a JSON object"
        role, content = message.get("role"), message.get("content")
        if role not in ROLES:
            return f"message {number} has an unknown role {role!r}"
        if role == "system" and number > 1:
            return "the system message must come first"
        if role in ("system", "user", "tool") and not (isinstance(content, str) and content.strip()):
            return f"message {number}: {role} message has no text"
        if role == "tool" and not (previous and (previous["role"] == "tool" or previous.get("tool_calls"))):
            return f"message {number}: tool result with no tool call before it"
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if content is not None and not isinstance(content, str):
                return f"message {number}: assistant content must be text"
            if not isinstance(calls, list):
                return f"message {number}: tool_calls must be a list"
            if not (content or "").strip() and not calls:
                return f"message {number}: assistant turn is empty"
            if "<think>" in (content or ""):
                return f"message {number}: assistant turn contains <think>; this data is for thinking off"
            for call in calls:
                problem = _tool_call_problem(call)
                if problem:
                    return f"message {number}: {problem}"
        previous = message
    if next((m["role"] for m in messages if m["role"] != "system"), None) != "user":
        return "the conversation must start with a user message (after any system message)"
    if messages[-1].get("role") != "assistant":
        return "the conversation must end with an assistant turn"
    return None


def read_conversations(path: str | os.PathLike[str]) -> list[dict]:
    """Every conversation in a ``.jsonl`` file, checked. Raises DataError naming
    the file and line of the first bad one."""
    path = Path(path)
    records = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as err:
                raise DataError(f"{path}:{number}: not valid JSON ({err})") from None
            issue = problem(record)
            if issue:
                where = f" (id {record['id']})" if isinstance(record, dict) and record.get("id") else ""
                raise DataError(f"{path}:{number}: {issue}{where}")
            records.append(record)
    if not records:
        raise DataError(f"{path}: no conversations")
    return records


def check_thinking_off(tokenizer: Any) -> bool:
    """Stop early unless thinking is off with ``enable_thinking=False``. True when the
    chat template ends a prompt with an empty think block, whatever its whitespace.
    False when the template never mentions thinking, so there is nothing to turn off
    (Granite-4.0-1B). That reads the template, not the prompt: a prompt with no think
    tag is also what a model gets when the switch was ignored, and Qwen3's template
    with thinking on writes no tag either, because the model opens the block itself."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    if EMPTY_THINK_BLOCK.search(prompt):
        return True
    if "think" not in (tokenizer.chat_template or "").lower():
        return False
    raise DataError(
        "This chat template doesn't end the prompt with an empty think block when enable_thinking=False, "
        f"so it can't train a model with thinking off. The prompt ends with {prompt[-40:]!r}."
    )


def render_turns(tokenizer: Any, record: dict) -> list[tuple[str, str]]:
    """``(prompt, target)`` text for each assistant turn, with thinking off.

    The template ends every message with a newline after the end-of-turn token. The
    model stops at that token, so the target stops there too.
    """
    messages, tools = record["messages"], record.get("tools") or None
    end_of_turn = tokenizer.eos_token
    turns = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(
            messages[:index], tools=tools, add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        full = tokenizer.apply_chat_template(
            messages[: index + 1], tools=tools, enable_thinking=False, tokenize=False
        )
        where = f"conversation {record.get('id', '?')}, message {index + 1}"
        if not full.startswith(prompt):
            raise DataError(f"{where}: the chat template renders the conversation before this turn "
                            "differently on its own, so the prompt can't be separated from the target")
        target = full[len(prompt):]
        end = target.rfind(end_of_turn)
        if end < 0 or target[end + len(end_of_turn):].strip():
            raise DataError(f"{where}: the turn doesn't end with the end-of-turn token {end_of_turn!r}")
        turns.append((prompt, target[: end + len(end_of_turn)]))
    return turns


def build_examples(tokenizer: Any, records: list[dict], max_length: int) -> tuple[list[dict], int]:
    """Token ids plus a ``completion_mask`` (1 = counts towards the loss) for every
    assistant turn, and how many examples were dropped for being longer than
    ``max_length``. Long examples are dropped, not cut, because cutting would lose
    the end of the answer.

    Prompt and target are tokenized separately, as at answer time: the model sees
    the prompt's tokens and writes the target's after them.
    """
    examples, dropped = [], 0
    for record in records:
        for prompt, target in render_turns(tokenizer, record):
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
            if len(prompt_ids) + len(target_ids) > max_length:
                dropped += 1
                continue
            examples.append({
                "input_ids": prompt_ids + target_ids,
                "completion_mask": [0] * len(prompt_ids) + [1] * len(target_ids),
            })
    return examples, dropped
