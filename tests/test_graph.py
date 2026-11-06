"""T7 (Tools & app): the LangGraph assistant gives the same results as ``loop.answer`` (project log row 177).

These tests define "done" for ``ota.agent.graph``. They fail with NotImplementedError until it is built
(``xfail(strict=True)``); when they pass, delete the markers. No model or search index is needed: the
backend plays a script of turns, and search returns made-up pieces, so both engines see the same inputs.
The last test replays the shipped model's 117 core_qa conversations when that run folder is on your laptop
(it is in the Drive folder's handover/results_runs_7Nov.zip).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import pytest

from ota.agent import graph, loop, prompt
from ota.agent.backends import FakeBackend, ToolCall, Turn
from ota.tools import registry

TODO = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="T7: ota.agent.graph not built yet")
SHIPPED_CORE_QA = Path("results/runs/20261103_e1_f0ad1a")  # Qwen3.5-2B on core_qa, 3 Nov (project log row 164)
TIMING = {"latency_s", "ttft_s", "gen_tokens_per_s"}
ANSWER = json.dumps({"triage": "URGENT", "steps": ["Call 119.", "Press firmly on the wound."], "warnings": [],
                     "citations": ["fake_0"], "evacuate": {"recommended": True, "reason": "deep cut"},
                     "casualty_report": None})


def fake_search(query: str, k: int = 3, country: str | None = None) -> list[dict]:
    return [{"chunk_id": f"fake_{i}", "source_id": "fake", "title": "Fake manual", "section": f"Section {i}",
             "country": country, "text": f"Piece {i} about {query}."} for i in range(k)]


def tools(name, arguments):
    return registry.run_tool(name, arguments, functions={**registry.FUNCTIONS, "search_manuals": fake_search})


def turn(*calls: ToolCall, text: str = "") -> Turn:
    return Turn(text=text, raw_text=text, tool_calls=list(calls), prompt_tokens=100, completion_tokens=20)


def done(text: str = ANSWER) -> Turn:
    return turn(text=text)


SEARCH = ToolCall("search_manuals", {"query": "deep cut bleeding", "k": 3})
CONTACTS_JP = ToolCall("emergency_contacts", {"country_code": "JP"})
SCENARIOS = {
    "answers at once": [done()],
    "searches, then answers": [turn(SEARCH), done()],
    "two tools in one turn": [turn(CONTACTS_JP, SEARCH), done()],
    "a broken call, then a search": [turn(ToolCall(None, None, error="couldn't read the tool call", raw="{bad")),
                                     turn(SEARCH), done()],
    "a tool error goes back to the model": [turn(ToolCall("heat_index", {"temp_c": "hot"})), done()],
    "the fourth search breaks the search budget": [turn(SEARCH), turn(SEARCH), turn(SEARCH), turn(SEARCH), done()],
    "six tool turns use up the steps": [turn(CONTACTS_JP)] * 6 + [done()],
    "plain text, not JSON": [turn(SEARCH), done("Press on the wound.")],
}
TEXT = "My friend cut his shin badly on a rock near the Kumano Kodo, it's still bleeding."
PROFILE = {"country": "JP", "terrain": "forested pilgrimage trail"}


def settings() -> loop.Settings:
    return loop.Settings(system_messages=prompt.system_messages("tuned"), max_steps=6, max_retrieval_calls=3)


def comparable(result: loop.Result) -> dict:
    """A result without its timings, which differ between any two runs."""
    out = {k: v for k, v in dataclasses.asdict(result).items() if k not in TIMING}
    out["trace"] = [{k: v for k, v in line.items() if k != "latency_ms"} for line in out["trace"]]
    return out


def both(script: list[Turn], text: str = TEXT, profile: dict | None = PROFILE) -> tuple[dict, dict]:
    expected = loop.answer(text, profile, FakeBackend(copy.deepcopy(script)), settings(), tools=tools)
    got = graph.answer(text, profile, FakeBackend(copy.deepcopy(script)), settings(), tools=tools)
    return comparable(expected), comparable(got)


@TODO
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_the_graph_gives_the_loops_result(name):
    expected, got = both(SCENARIOS[name])
    assert got == expected


@TODO
def test_no_trip_details_and_a_guessed_country():
    """Without a trip form the country is guessed, and the loop gives a guessed country no numbers (loop._run_tool)."""
    expected, got = both([turn(ToolCall("emergency_contacts", {"country_code": "NP"})), done()],
                         text="I think we're in Nepal, my friend is vomiting at 4,000 m", profile=None)
    assert got == expected


@TODO
def test_build_returns_a_compiled_graph_with_a_picture():
    compiled = graph.build(FakeBackend([done()]), settings(), tools)
    assert hasattr(compiled, "invoke")
    assert "graph" in compiled.get_graph().draw_mermaid()


def stored_script(messages: list[dict]) -> list[Turn]:
    """The model's turns of a saved conversation, as a script the fake backend plays back."""
    script = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        calls = [ToolCall(c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls") or []]
        script.append(turn(*calls, text=message.get("content") or ""))
    return script


@TODO
def test_the_shipped_models_core_qa_conversations_give_the_same_results():
    """All 117 core_qa conversations of the shipped model, replayed through both engines."""
    if not (SHIPPED_CORE_QA / "conversations.jsonl").is_file():
        pytest.skip(f"{SHIPPED_CORE_QA} isn't here: unzip the Drive folder's handover/results_runs_7Nov.zip")
    items = {json.loads(line)["id"]: json.loads(line) for line in
             Path("data/eval/core_qa.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    differ = []
    for line in (SHIPPED_CORE_QA / "conversations.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        item = items[row["item_id"]]
        expected, got = both(stored_script(row["messages"]), item["user_message"], item.get("trip_profile") or None)
        if got != expected:
            differ.append(row["item_id"])
    assert differ == [], f"{len(differ)} of {len(items)} differ, first: {differ[:5]}"
