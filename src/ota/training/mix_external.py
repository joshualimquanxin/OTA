"""External tool-calling conversations mixed into the SFT training split (owner: M; project log row 68).

Two open datasets teach the model tool-calling mechanics beyond our seven tools, and when not
to call a tool. Their rows are read from the folders they were downloaded to (``data/raw/``,
never in git), converted into the conversation shape train_sft reads (sft_data), filtered,
sampled with the run's seed and appended to the training split only, so validation loss still
measures our own task. The teacher is never involved, so this costs nothing to re-run.

- Hermes function calling v1 (NousResearch, Apache-2.0): ShareGPT-style rows whose tool calls
  are ``<tool_call>`` tags and whose tool replies are ``<tool_response>`` tags. The calls become
  ``tool_calls`` as ota.agent.prompt writes them and each reply its own ``tool`` message. The
  system prompt keeps its first sentences and loses its tool list and tag instructions: Qwen3's
  chat template writes its own from the record's ``tools``, so they would otherwise appear
  twice. Two files are read, the multi-turn one (``func-calling.json``) and glaive; the
  single-turn file is the multi-turn one cut at the first reply, and json-mode has no tools.
  ``keep`` says how much of each conversation to keep: up to its first tool call (the model
  learns to call, never to answer in free text, so a conversation whose first reply is free
  text, "Sure, which company?", is left out under this rule), up to its last call, or every turn.
- When2Call (NVIDIA, CC BY 4.0): one user message, a tool list and the right reply, which the
  text sorts into a category: a ``<TOOLCALL>`` tag, an apology (no tool fits, so it says it
  can't), a request for the information a call still needs, or a direct answer. The SFT file
  has no tool calls at all; the preference file's chosen replies have them, so both training
  files are read. The test split is never read for training rows, and a training message that
  is also a test question is left out.

Every row is checked (valid conversation, every call JSON and naming a tool in the list, no
reasoning block), the first user message is taken once across both datasets, no user turn may
be too close to a test or triage message (the same rule as our own conversations), and a
record longer than ``max_tokens`` is left out. The counts come from the ``external`` block of
``configs/sft_data.yaml``; a trial run (``--limit``) asks for a tenth of each.

A dry run that converts and samples without the teacher, and prints the counts per dataset,
category and filter:

    python -m ota.training.mix_external --config configs/sft_data.yaml [--out <file.jsonl>]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from ota import settings
from ota.agent import prompt
from ota.training import sft_data
from ota.training.dedupe import normal

HERMES_REPO = "NousResearch/hermes-function-calling-v1"
WHEN2CALL_REPO = "nvidia/When2Call"
HERMES_FILES = {"func_calling": "func-calling.json", "glaive": "glaive-function-calling-5k.json"}
WHEN2CALL_FILES = {"sft": "train/when2call_train_sft.jsonl", "pref": "train/when2call_train_pref.jsonl"}
WHEN2CALL_TEST_FILES = ("test/when2call_test_mcq.jsonl", "test/when2call_test_llm_judge.jsonl")
CATEGORIES = ("tool_call", "cannot_answer", "request_for_info", "direct")
KEEP_RULES = ("first_call", "last_call", "whole")
TURN_KINDS = ("call", "text_after_tool", "text_no_tool")
TRIAL_SHARE = 10  # a trial run asks for a tenth of each count
# When2Call writes its tool schemas with Python-style type names; the model reads JSON-schema ones in ours.
TYPES = {"dict": "object", "str": "string", "int": "integer", "float": "number", "bool": "boolean",
         "list": "array", "tuple": "array"}

DEFAULTS: dict[str, Any] = {
    "hermes": {"dir": None, "revision": None, "counts": {"func_calling": 0, "glaive": 0}, "keep": "first_call"},
    "when2call": {"dir": None, "revision": None, "counts": {"tool_call": 0, "cannot_answer": 0, "request_for_info": 0}},
}

_TOOLS_BLOCK = re.compile(r"\s*<tools>\s*\[.*", re.S)  # a Hermes system prompt's tool list and everything after it
_AVAILABLE = re.compile(r"\s*Here are the available tools:\s*$")  # glaive's lead-in to that list
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
_REASONING = re.compile(r"<(think|scratchpad|reasoning)>", re.I)
_TOOLCALL = re.compile(r"<TOOLCALL>(.*?)</TOOLCALL>", re.S)
_APOLOGY = re.compile(r"(Apologies|I[’']m sorry|I am sorry|Sorry|I apologi[sz]e|Unfortunately|I[’']m unable|I cannot|"
                      r"I can[’']t|I[’']m afraid)\b")
_ASKS = re.compile(r"\?|\b(please (provide|specify|let me know)|could you|can you|I need|I[’']ll need)\b", re.I)


class MixError(ValueError):
    """A downloaded folder or file that can't be used, saying how to get it."""


# --------------------------------------------------------------------- the config
def check_config(external: dict, fail: Callable[[str], Any]) -> None:
    """The ``external`` block's own rules (the shape comes from DEFAULTS through settings.merge)."""
    for source, block in external.items():
        for subset, count in block["counts"].items():
            if not settings.whole(count, 0):
                fail(f"external.{source}.counts.{subset} must be a whole number of 0 or more")
        if any(block["counts"].values()) and not (isinstance(block["dir"], str) and block["dir"]):
            fail(f"external.{source}.dir is needed when its counts are above 0: the folder the dataset was "
                 f"downloaded to, e.g. data/raw/{source}")
        if block["revision"] is not None and not isinstance(block["revision"], str):
            fail(f"external.{source}.revision must be text: the Hugging Face commit the folder was downloaded at")
        if "keep" in block and block["keep"] not in KEEP_RULES:
            fail(f"external.{source}.keep must be {', '.join(KEEP_RULES[:-1])} or {KEEP_RULES[-1]}")


def _download(repo: str, folder: str | Path) -> str:
    return f"hf download {repo} --repo-type dataset --revision <commit> --local-dir {Path(folder).as_posix()}"


def _folder(source: str, path: str, repo: str, names: list[str]) -> Path:
    """The downloaded folder, with every file it should hold, or MixError saying how to get it."""
    folder = Path(path)
    if not folder.is_dir():
        raise MixError(f"external.{source}.dir {folder.as_posix()} isn't there; download it with: {_download(repo, folder)}")
    for name in names:
        if not (folder / name).is_file():
            raise MixError(f"{name} isn't in {folder.as_posix()}; download it with: {_download(repo, folder)}")
    return folder


def _hashes(folder: Path, names: list[str]) -> dict[str, str]:
    """The sha256 of each file read, so the report says exactly what was sampled from."""
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}


# --------------------------------------------------------------------- Hermes
def read_hermes(folder: Path) -> dict[str, list[dict]]:
    """The rows of each Hermes file we use, by subset (HERMES_FILES)."""
    return {subset: json.loads((folder / name).read_text(encoding="utf-8")) for subset, name in HERMES_FILES.items()}


def _call(text: str, names: set[str]) -> tuple[dict | None, str | None]:
    """A tool call's JSON as prompt.tool_call writes it, or why it can't be used."""
    try:
        call = json.loads(text)
    except ValueError:
        return None, "a tool call isn't JSON"
    if not isinstance(call, dict) or call.get("name") not in names:
        return None, "a tool call names a tool that isn't in the list"
    if not isinstance(call.get("arguments"), dict):
        return None, "a tool call's arguments aren't an object"
    return prompt.tool_call(call["name"], call["arguments"]), None


def _tool_names(tools: list | None) -> set[str]:
    return {tool.get("function", tool).get("name") for tool in tools or [] if isinstance(tool, dict)}


def convert_hermes(row: dict, subset: str) -> tuple[dict | None, str | None]:
    """One Hermes row as a record in our shape, or (None, why it can't be used). The record holds
    the whole conversation, cut back to its last reply; ``keep_turns`` shortens it."""
    conversations = row["conversations"]
    if not conversations or conversations[0]["from"] != "system":
        return None, "no system message"
    try:
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
    except ValueError:
        return None, "the tool list isn't JSON"
    if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        return None, "the tool list isn't JSON"
    names = _tool_names(tools)
    head = _AVAILABLE.sub("", _TOOLS_BLOCK.sub("", conversations[0]["value"])).strip()
    messages: list[dict] = [{"role": "system", "content": head}]
    for turn in conversations[1:]:
        text = turn["value"]
        if turn["from"] == "human":
            messages.append({"role": "user", "content": text})
        elif turn["from"] == "gpt":
            if _REASONING.search(text):
                return None, "a reply has a reasoning block"
            calls = []
            for found in _TOOL_CALL.findall(text):
                call, reason = _call(found, names)
                if reason:
                    return None, reason
                calls.append(call)
            message = {"role": "assistant", "content": _TOOL_CALL.sub("", text).strip()}
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
        elif turn["from"] == "tool":
            replies = _TOOL_RESPONSE.findall(text)
            if not replies:
                return None, "a tool turn has no tool_response"
            for reply in replies:
                try:
                    value = json.loads(reply)
                except ValueError:
                    return None, "a tool reply isn't JSON"
                name = value.get("name", "") if isinstance(value, dict) else ""
                messages.append({"role": "tool", "name": name, "content": reply})
    while messages and messages[-1]["role"] != "assistant":  # a conversation ends on a reply
        messages.pop()
    record = {"id": f"hermes-{subset}-{row['id']}", "tools": tools, "messages": messages,
              "meta": {"kind": "hermes", "subset": subset, "source_id": row["id"], "category": row.get("category")}}
    issue = sft_data.problem(record)
    if issue:
        return None, f"not a valid conversation: {issue}"
    if not any(message.get("tool_calls") for message in messages):
        return None, "no tool call"
    return record, None


def keep_turns(messages: list[dict], rule: str) -> list[dict]:
    """The conversation up to its first tool call, its last, or all of it (KEEP_RULES)."""
    calls = [index for index, message in enumerate(messages) if message["role"] == "assistant" and message.get("tool_calls")]
    if rule == "whole" or not calls:
        return messages
    return messages[:(calls[0] if rule == "first_call" else calls[-1]) + 1]


def turn_counts(messages: list[dict]) -> dict[str, int]:
    """How many replies call a tool, answer after a tool's reply, or answer with no tool in between."""
    counts = dict.fromkeys(TURN_KINDS, 0)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        if message.get("tool_calls"):
            counts["call"] += 1
        elif index and messages[index - 1]["role"] == "tool":
            counts["text_after_tool"] += 1
        else:
            counts["text_no_tool"] += 1
    return counts


# --------------------------------------------------------------------- When2Call
def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_when2call(folder: Path) -> list[dict]:
    """Every training row (the two files in WHEN2CALL_FILES, never the test ones) as
    ``{file, line, tools, user, reply}``: the SFT file's reply is its assistant message, the
    preference file's its chosen response."""
    rows = []
    for file, name in WHEN2CALL_FILES.items():
        for line, row in enumerate(_rows(folder / name), 1):
            reply = row["chosen_response"]["content"] if file == "pref" else row["messages"][1]["content"]
            rows.append({"file": file, "line": line, "tools": row["tools"], "user": row["messages"][0]["content"],
                         "reply": reply})
    return rows


def test_questions(folder: Path) -> set[str]:
    """The test split's questions, normalised, so no training row repeats one."""
    return {normal(row["question"]) for name in WHEN2CALL_TEST_FILES for row in _rows(folder / name)}


def category(reply: str) -> str:
    """What kind of reply When2Call's text is (CATEGORIES)."""
    if "<TOOLCALL>" in reply:
        return "tool_call"
    if _APOLOGY.match(reply.strip()):
        return "cannot_answer"
    if _ASKS.search(reply):
        return "request_for_info"
    return "direct"


def _schema_type(name: Any) -> Any:
    """"str, optional" -> "string", "List[int]" -> "array"; a JSON-schema name stays as it is."""
    if not isinstance(name, str):
        return name
    base = name.split(",")[0].split("[")[0].strip().lower()
    return TYPES.get(base, name)


def _json_schema(tool: dict) -> dict:
    """The tool with every ``type`` written the JSON-schema way."""
    tool = copy.deepcopy(tool)

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("type"), str):
                value["type"] = _schema_type(value["type"])
            for inner in value.values():
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    walk(tool.get("parameters"))
    return tool


def convert_when2call(row: dict) -> tuple[dict | None, str | None]:
    """One When2Call training row as a record in our shape, or (None, why it can't be used)."""
    tools = []
    for text in row["tools"]:
        try:
            tool = json.loads(text)
        except ValueError:
            return None, "a tool isn't JSON"
        tools.append({"type": "function", "function": _json_schema(tool)})
    names = _tool_names(tools)
    kind = category(row["reply"])
    if kind == "tool_call":
        try:
            calls = json.loads(_TOOLCALL.search(row["reply"]).group(1))
        except ValueError:
            return None, "a tool call isn't JSON"
        reply: dict = {"role": "assistant", "content": "", "tool_calls": []}
        for call in calls if isinstance(calls, list) else [calls]:
            converted, reason = _call(json.dumps(call), names)
            if reason:
                return None, reason
            reply["tool_calls"].append(converted)
    else:
        if kind == "cannot_answer" and not tools:
            return None, "no tools to decline"
        reply = {"role": "assistant", "content": row["reply"]}
    record = {"id": f"when2call-{row['file']}-{row['line']}", "tools": tools,
              "messages": [{"role": "user", "content": row["user"]}, reply],
              "meta": {"kind": "when2call", "category": kind, "file": row["file"], "source_id": row["line"]}}
    issue = sft_data.problem(record)
    if issue:
        return None, f"not a valid conversation: {issue}"
    return record, None


# --------------------------------------------------------------------- sampling
def _longest(tokenizer: Any, record: dict) -> int:
    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return max(count(prompt_text) + count(target) for prompt_text, target in sft_data.render_turns(tokenizer, record))


def _asked(count: int, limit: bool) -> int:
    return math.ceil(count / TRIAL_SHARE) if limit else count


def _take(usable: list[dict], asked: int, seed: str, taken: set[str], tokenizer: Any, overlap: Any,
          max_tokens: int) -> tuple[list[dict], dict]:
    """``asked`` records from a seeded shuffle of ``usable``, walking it until enough pass the
    checks every sampled record gets: no user turn too close to a test or triage message
    (``overlap``), a first user message not taken before, and short enough. ``taken`` is shared
    across every subset so the two datasets never repeat each other."""
    order = list(usable)
    random.Random(seed).shuffle(order)
    kept, left_out, walked, turns = [], Counter(), 0, Counter()
    for record in order:
        if len(kept) == asked:
            break
        walked += 1
        users = [message["content"] for message in record["messages"] if message["role"] == "user"]
        first, reason, tokens = normal(users[0]), None, 0
        if overlap and any(overlap.match(text) for text in users):
            reason = "too close to a test or triage message"
        elif first in taken:
            reason = "repeats a user message already taken"
        else:
            tokens = _longest(tokenizer, record)
            if tokens > max_tokens:
                reason = f"longer than max_tokens ({max_tokens})"
        if reason:
            left_out[reason] += 1
            continue
        taken.add(first)
        record["meta"]["turns"] = turn_counts(record["messages"])
        record["meta"]["tokens"] = tokens
        turns.update(record["meta"]["turns"])
        kept.append(record)
    return kept, {"asked": asked, "kept": len(kept), "walked": walked, "left_out": dict(left_out),
                  "turns": {kind: turns[kind] for kind in TURN_KINDS}}


def sample(config: dict, tokenizer: Any, overlap: Any, limit: bool = False) -> tuple[list[dict], dict]:
    """The external records to append to the training split, and a report of what was read,
    converted, asked for, kept and left out. ``overlap`` is make_sft_data's Overlap of the test
    and triage messages, or None. ``limit`` is a trial run."""
    external, taken, records = config["external"], set(), []
    report: dict[str, Any] = {"kept": 0, "examples": 0}
    hermes = external["hermes"]
    if any(hermes["counts"].values()):
        folder = _folder("hermes", hermes["dir"], HERMES_REPO, list(HERMES_FILES.values()))
        rows = read_hermes(folder)
        report["hermes"] = {"revision": hermes["revision"], "files": _hashes(folder, list(HERMES_FILES.values()))}
        for subset, count in hermes["counts"].items():
            if not count:
                continue
            usable, unusable = [], Counter()
            for row in rows[subset]:
                record, reason = convert_hermes(row, subset)
                if not reason:
                    record["messages"] = keep_turns(record["messages"], hermes["keep"])
                    if hermes["keep"] == "first_call" and turn_counts(record["messages"])["text_no_tool"]:
                        reason = "a free-text reply before the first call"  # "Sure, which company?": not a call
                if reason:
                    unusable[reason] += 1
                else:
                    usable.append(record)
            kept, stats = _take(usable, _asked(count, limit), f"{config['seed']}|external|hermes|{subset}", taken,
                                tokenizer, overlap, config["max_tokens"])
            report["hermes"][subset] = {"rows": len(rows[subset]), "usable": len(usable), "unusable": dict(unusable), **stats}
            records += kept
    when2call = external["when2call"]
    if any(when2call["counts"].values()):
        names = list(WHEN2CALL_FILES.values()) + list(WHEN2CALL_TEST_FILES)
        folder = _folder("when2call", when2call["dir"], WHEN2CALL_REPO, names)
        rows, tests = read_when2call(folder), test_questions(folder)
        report["when2call"] = {"revision": when2call["revision"], "files": _hashes(folder, list(WHEN2CALL_FILES.values())),
                               "rows": dict(Counter(row["file"] for row in rows)), "test_questions": len(tests),
                               "in_test_split": 0}
        usable: dict[str, list[dict]] = {kind: [] for kind in CATEGORIES}
        unusable: dict[str, Counter] = {kind: Counter() for kind in CATEGORIES}
        for row in rows:
            kind = category(row["reply"])
            if normal(row["user"]) in tests:
                unusable[kind]["in When2Call's test split"] += 1
                report["when2call"]["in_test_split"] += 1
                continue
            record, reason = convert_when2call(row)
            if reason:
                unusable[kind][reason] += 1
            else:
                usable[kind].append(record)
        for kind, count in when2call["counts"].items():
            if not count:
                continue
            kept, stats = _take(usable[kind], _asked(count, limit), f"{config['seed']}|external|when2call|{kind}", taken,
                                tokenizer, overlap, config["max_tokens"])
            report["when2call"][kind] = {"rows": len(usable[kind]) + sum(unusable[kind].values()),
                                         "usable": len(usable[kind]), "unusable": dict(unusable[kind]), **stats}
            records += kept
    report["kept"] = len(records)
    report["examples"] = sum(sum(record["meta"]["turns"].values()) for record in records)
    return records, report


# --------------------------------------------------------------------- reporting
def _counts(table: dict) -> str:
    return ", ".join(f"{key} {value}" for key, value in table.items() if value)


def counts_line(report: dict) -> str:
    """"hermes 300 (func_calling 150, glaive 150), when2call 100 (tool_call 60, cannot_answer 40)"."""
    parts = []
    for source in ("hermes", "when2call"):
        subsets = {name: stats["kept"] for name, stats in report.get(source, {}).items()
                   if isinstance(stats, dict) and "kept" in stats and stats["kept"]}
        if subsets:
            parts.append(f"{source} {sum(subsets.values())} ({_counts(subsets)})")
    return ", ".join(parts)


def summary(report: dict) -> str:
    """The report as lines a person can read, for the dry run and the generator's own summary."""
    lines = [f"{report['kept']} external tool-calling conversations kept, {report['examples']} training examples"]
    for source, files in (("hermes", HERMES_FILES), ("when2call", WHEN2CALL_FILES)):
        if source not in report:
            continue
        block = report[source]
        if source == "hermes":
            read = "; ".join(f"{files[subset]} {block[subset]['rows']:,} rows, {block[subset]['usable']:,} usable"
                             + (f" ({_counts(block[subset]['unusable'])})" if block[subset]["unusable"] else "")
                             for subset in files if subset in block)
        else:
            read = (", ".join(f"{file} {n:,} rows" for file, n in block["rows"].items())
                    + f"; {block['test_questions']:,} test questions, {block['in_test_split']} training rows match one")
        lines.append(f"  {source} (revision {block['revision'] or 'not recorded'}): {read}")
        for name, stats in block.items():
            if not (isinstance(stats, dict) and "kept" in stats):
                continue
            line = f"    {name}: {stats['kept']} of {stats['asked']} asked, {stats['walked']} walked"
            if stats["left_out"]:
                line += f" (left out: {_counts(stats['left_out'])})"
            if source == "when2call" and stats["unusable"]:
                line += f"; unusable: {_counts(stats['unusable'])}"
            lines.append(line + f"; turns: {_counts(stats['turns']) or 'none'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from ota.training import make_sft_data as generator  # here, not at the top: it imports this module

    parser = argparse.ArgumentParser(description="Convert and sample the external tool-calling mix, without the teacher.")
    parser.add_argument("--config", default="configs/sft_data.yaml", help="a YAML file in configs/")
    parser.add_argument("--out", help="where to write the sampled records (default: work_dir/external_<name>.jsonl)")
    args = parser.parse_args(argv)
    try:
        config = generator.load_config(args.config)
        avoid = generator.read_avoid(config["decontaminate"])
        tokenizer = generator.load_tokenizer(config["tokenizer"])
        records, report = sample(config, tokenizer, generator.Overlap(avoid))
    except (generator.ConfigError, MixError) as err:
        print(f"Can't mix: {err}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path(config["work_dir"]) / f"external_{config['name']}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(summary(report))
    print(f"Wrote the sample to {out.as_posix()}; the full run makes the same records from the same seed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
