"""T7 (Tools & app): the LangGraph assistant gives the same results as ``loop.answer`` (project log row 177).

These tests define "done" for ``ota.agent.graph`` (built for T7; the to-do markers are gone). No model or search index is needed: the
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


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_the_graph_gives_the_loops_result(name):
    expected, got = both(SCENARIOS[name])
    assert got == expected


def test_no_trip_details_and_a_guessed_country():
    """Without a trip form the country is guessed, and the loop gives a guessed country no numbers (loop._run_tool)."""
    expected, got = both([turn(ToolCall("emergency_contacts", {"country_code": "NP"})), done()],
                         text="I think we're in Nepal, my friend is vomiting at 4,000 m", profile=None)
    assert got == expected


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


# --------------------------------------------------------------------- beyond the to-do tests (Nixon, T7)
import random

from ota.agent.backends import BackendError

RANDOM_CALLS = [
    SEARCH,
    ToolCall("search_manuals", {"query": "snake bite", "k": 2, "country": "MY"}),
    CONTACTS_JP,
    ToolCall("emergency_contacts", {"country_code": "NP"}),
    ToolCall("emergency_contacts", {"country_code": "XX"}),
    ToolCall("heat_index", {"temp_c": 33, "rh": 80}),
    ToolCall("heat_index", {"temp_c": "hot"}),
    ToolCall("wind_chill", {"temp_c": 20, "wind_kmh": 30}),
    ToolCall("water_plan", {"hours": 6, "temp_c": 30, "exertion": "moderate", "people": 4}),
    ToolCall("no_such_tool", {}),
    ToolCall(None, None, error="couldn't read the tool call", raw="{bad json"),
]
RANDOM_TEXTS = [(TEXT, PROFILE), ("Snake bit my ankle, Malaysia, 2 hours from the trailhead.", {"country": "MY"}),
                ("I think we're in Nepal, my friend is vomiting at 4,000 m", None), ("hello", {})]


def random_case(rng: random.Random) -> tuple[list[Turn], str, dict | None, loop.Settings]:
    """A made-up conversation: random tool turns with timings, ending in an answer, and random budgets."""
    max_steps, max_searches = rng.randint(0, 7), rng.randint(0, 4)
    script = []
    for _ in range(max_steps + 1):
        if rng.random() < 0.25:
            text = rng.choice([ANSWER, "Press on the wound.", ""])
            calls = []
        else:
            text = rng.choice(["", "Let me check.", "Searching the manuals."])
            calls = [copy.deepcopy(rng.choice(RANDOM_CALLS)) for _ in range(rng.randint(1, 3))]
        script.append(Turn(text=text, raw_text=text, tool_calls=calls, prompt_tokens=rng.randint(50, 900),
                           completion_tokens=rng.randint(5, 200), ttft_s=rng.choice([None, 0.5, 1.25]),
                           gen_s=rng.choice([None, 0.8, 2.0]), truncated=rng.random() < 0.1))
    text, profile = rng.choice(RANDOM_TEXTS)
    return script, text, copy.deepcopy(profile), loop.Settings(prompt.system_messages("tuned"), max_steps, max_searches)


def strict(result: loop.Result) -> dict:
    """``comparable`` plus the timings that come from the script, not the clock."""
    out = comparable(result)
    out["ttft_s"] = result.ttft_s
    out["gen_tokens_per_s"] = result.gen_tokens_per_s
    return out


@pytest.mark.parametrize("seed", range(300))
def test_the_graph_matches_the_loop_on_random_conversations(seed):
    """Random scripts, budgets (including none), countries and tools: same result, and the model is shown the
    same messages at every turn."""
    script, text, profile, settings_ = random_case(random.Random(seed))
    loop_backend, graph_backend = FakeBackend(copy.deepcopy(script)), FakeBackend(copy.deepcopy(script))
    expected = loop.answer(text, profile, loop_backend, settings_, tools=tools)
    got = graph.answer(text, profile, graph_backend, settings_, tools=tools)
    assert strict(got) == strict(expected)
    assert graph_backend.seen == loop_backend.seen


def test_a_backend_that_fails_raises_as_the_loop_does():
    with pytest.raises(BackendError):
        loop.answer(TEXT, PROFILE, FakeBackend([]), settings(), tools=tools)
    with pytest.raises(BackendError):
        graph.answer(TEXT, PROFILE, FakeBackend([]), settings(), tools=tools)


def test_a_full_step_budget_stays_inside_the_recursion_limit():
    """Twelve tool turns in a row: LangGraph must not stop the graph before the step budget does."""
    big = loop.Settings(prompt.system_messages("tuned"), max_steps=12, max_retrieval_calls=3)
    script = [turn(CONTACTS_JP)] * 12
    expected = loop.answer(TEXT, PROFILE, FakeBackend(list(script)), big, tools=tools)
    got = graph.answer(TEXT, PROFILE, FakeBackend(list(script)), big, tools=tools)
    assert comparable(got) == comparable(expected) and got.steps == 12 and got.budget_exhausted


def test_the_graph_has_a_model_node_and_a_tools_node():
    picture = graph.build(FakeBackend([done()]), settings(), tools).get_graph().draw_mermaid()
    assert graph.MODEL in picture and graph.TOOLS in picture
