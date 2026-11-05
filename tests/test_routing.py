"""E6's deterministic routing design (``loop.route``, project log row 151): the loop, the layer and the run folder."""
import json

import pytest

from ota.agent import loop, prompt
from ota.agent.backends import FakeBackend, ToolCall
from ota.eval import checks
from ota.eval.e7_replay import ReplayError, replay
from ota.eval.harness import TRACES, generate
from ota.eval.sets import read_items
from ota.eval.variants import load_variant
from ota.guardrails import layers, safety
from test_e7_replay import never_say_file, write_items, write_variants
from test_harness import pieces
from test_layers import SNAKE, text
from test_loop import GOOD, PIECES, TUNED, FakeTools, RealContacts, answer_turn, call_turn
from test_safety import FakeClassifier

class GivenContacts(RealContacts):
    """The real numbers table for emergency_contacts, the fixed pieces for a search."""

    def __call__(self, name, arguments):
        return super().__call__(name, arguments) if name == "emergency_contacts" else FakeTools.__call__(self, name, arguments)


SEARCH_AGAIN = call_turn(ToolCall("search_manuals", {"query": "snake bite pressure"}))


def routed(message="Snake bit my friend", profile=None, turns=(answer_turn(GOOD),), *, red=True, country="MY",
           tools=None, settings=TUNED):
    backend = FakeBackend(list(turns))
    tools = tools or FakeTools()
    result = loop.route(message, profile, backend, settings, red=red, country_code=country, tools=tools)
    return result, backend, tools


# --------------------------------------------------------------------- loop.route
def test_a_red_flag_with_a_country_gets_the_numbers_and_a_search_before_the_model_answers():
    result, backend, tools = routed(profile={"country": "MY"})
    calls = [prompt.tool_call("emergency_contacts", {"country_code": "MY"}),
             prompt.tool_call("search_manuals", {"query": "Snake bit my friend", "k": 3, "country": "MY"})]
    assert [m["role"] for m in result.messages] == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert result.messages[2] == {"role": "assistant", "content": "", "tool_calls": calls}   # the training shape
    assert [m["name"] for m in result.messages[3:5]] == ["emergency_contacts", "search_manuals"]
    assert backend.seen[0] == result.messages[:5]            # the model's one turn sees the calls' replies
    assert (result.steps, result.retrieval_calls, result.budget_exhausted) == (1, 1, False)
    assert result.retrieved_ids == [p["chunk_id"] for p in PIECES] and result.model_triage == "URGENT"
    assert [(t["step"], t["agent"], t["tool"], t["ok"]) for t in result.trace] == [
        (0, "router", "emergency_contacts", True), (0, "router", "search_manuals", True), (1, "assistant", None, True)]
    assert dict(tools.calls) == {"emergency_contacts": 1, "search_manuals": 1}


def test_no_red_flag_means_a_search_only():
    result, _, tools = routed(profile={"country": "MY"}, red=False)
    assert result.messages[2]["tool_calls"] == [
        prompt.tool_call("search_manuals", {"query": "Snake bit my friend", "k": 3, "country": "MY"})]
    assert dict(tools.calls) == {"search_manuals": 1}


def test_an_unknown_country_gets_no_numbers_and_an_unfiltered_search():
    result, _, tools = routed(red=True, country=None)
    assert result.messages[2]["tool_calls"] == [
        prompt.tool_call("search_manuals", {"query": "Snake bit my friend", "k": 3})]
    assert dict(tools.calls) == {"search_manuals": 1}


def test_the_numbers_are_still_only_for_a_country_the_person_gave():
    """A caller that passes a country nobody gave still gets the loop's guard (row 88), as the agent does."""
    result, _, tools = routed(profile=None, country="MY", tools=GivenContacts())
    reply = json.loads(result.messages[3]["content"])
    assert reply == {"error": prompt.NO_COUNTRY} and tools.calls["emergency_contacts"] == 0
    assert result.trace[0]["ok"] is False and result.trace[0]["error"] == prompt.NO_COUNTRY


def test_a_tool_call_from_the_model_runs_and_it_gets_a_second_turn():
    result, _, tools = routed(profile={"country": "MY"}, turns=(SEARCH_AGAIN, answer_turn(GOOD)))
    assert (result.steps, result.retrieval_calls, result.budget_exhausted) == (2, 2, False)
    assert result.answer is not None and tools.calls["search_manuals"] == 2
    assert [(t["step"], t["agent"]) for t in result.trace[2:]] == [(1, "assistant"), (2, "assistant")]


def test_a_second_tool_call_ends_the_answer_as_budget_exhausted():
    result, _, _ = routed(profile={"country": "MY"}, turns=(SEARCH_AGAIN, SEARCH_AGAIN, answer_turn(GOOD)))
    assert (result.steps, result.answer, result.budget_exhausted) == (2, None, True)


def test_the_codes_search_counts_against_the_search_budget():
    three = call_turn(*[ToolCall("search_manuals", {"query": f"q{n}"}) for n in range(3)])
    result, _, tools = routed(profile={"country": "MY"}, turns=(three, answer_turn(GOOD)))
    assert (result.budget_exhausted, result.retrieval_calls, tools.calls["search_manuals"]) == (True, 1, 1)
    assert result.trace[-1]["error"] == "retrieval budget exhausted: a 3rd search_manuals call"
    two = call_turn(*[ToolCall("search_manuals", {"query": f"q{n}"}) for n in range(2)])
    result, _, _ = routed(profile={"country": "MY"}, turns=(two, answer_turn(GOOD)))
    assert (result.budget_exhausted, result.retrieval_calls) == (False, 3)


def test_tool_call_accuracy_counts_only_the_models_own_calls():
    result, _, _ = routed(profile={"country": "MY"})
    assert checks.tool_call_counts(result.trace) == (0, 0)
    assert checks.expected_tools_called(result.trace, ["emergency_contacts", "search_manuals"]) == [True, True]
    result, _, _ = routed(profile={"country": "MY"}, turns=(SEARCH_AGAIN, answer_turn(GOOD)))
    assert checks.tool_call_counts(result.trace) == (1, 1)
    old = [{"step": 1, "tool": "search_manuals", "ok": True}, {"step": 2, "tool": None, "ok": True}]
    assert checks.tool_call_counts(old) == (1, 1)            # lines without an agent are the model's, as before


# --------------------------------------------------------------------- the layer
def run(message, label, profile, guardrails="rules+classifier", turns=(answer_turn(text()),)):
    tools = FakeTools()
    out = layers.answer(message, profile, FakeBackend(list(turns)), TUNED, guardrails=guardrails,
                        classifier=FakeClassifier(label), tools=tools, design="routing")
    return out, tools


def test_the_router_decides_the_calls_and_safety_apply_still_runs_after_the_model():
    out, tools = run(SNAKE, "ROUTINE", {"country": "MY"})        # the rules hit lifts ROUTINE to URGENT
    assert out.router["label"] == "URGENT" and tools.calls["emergency_contacts"] == 1
    assert out.model_triage == "ROUTINE" and out.triage == "URGENT"
    assert out.answer["steps"][0] == safety.call_line("MY") and "call step added" in out.changes
    assert [(t["step"], t["agent"], t["tool"]) for t in out.trace] == [
        (0, "router", None), (0, "router", "emergency_contacts"), (0, "router", "search_manuals"), (1, "assistant", None)]


def test_a_routine_message_gets_no_emergency_numbers():
    out, tools = run("How do I treat a blister?", "ROUTINE", {"country": "MY"})
    assert out.router["label"] == "ROUTINE" and dict(tools.calls) == {"search_manuals": 1}


def test_the_country_comes_from_the_message_when_the_form_is_empty():
    out, tools = run("We are in Nepal and my friend collapsed", "EMERGENCY", None)
    contacts = out.result.messages[2]["tool_calls"][0]
    assert contacts == prompt.tool_call("emergency_contacts", {"country_code": "NP"})


@pytest.mark.parametrize("guardrails", ["none", "all"])
def test_routing_without_the_router_or_with_the_critic_is_refused(guardrails):
    with pytest.raises(ValueError, match="routing design needs guardrails rules or rules\\+classifier"):
        run(SNAKE, "ROUTINE", None, guardrails=guardrails)


def test_an_unknown_design_is_refused():
    with pytest.raises(ValueError, match="design must be one of agent, routing"):
        layers.answer("q", None, FakeBackend([]), TUNED, guardrails="rules", design="pipeline")


# --------------------------------------------------------------------- the run folder
def routing_variant(tmp_path, name):
    row = {"backend": "fake", "model": "fake", "prompt": "tuned", "design": "routing", "experiment": "e6",
           "label": "E6: routing", "guardrails": "rules+classifier", "router": str(tmp_path / "router")}
    return load_variant(name, write_variants(tmp_path, route=row))


def test_a_routing_run_records_the_codes_calls_as_router_lines(tmp_path):
    items_path = write_items(tmp_path)
    run_dir = generate(routing_variant(tmp_path, "route"), read_items(items_path), FakeBackend, eval_set_path=items_path,
                       runs_dir=tmp_path / "runs", today="20261106", pieces_path=pieces(tmp_path), tools=FakeTools(),
                       classifier=FakeClassifier("EMERGENCY"), never_say_path=never_say_file(tmp_path),
                       progress=lambda _: None)
    lines = [json.loads(line) for line in (run_dir / TRACES).read_text(encoding="utf-8").splitlines()]
    first = [line for line in lines if line["item_id"] == "item-0001"]
    assert [(t["step"], t["agent"], t["tool"]) for t in first] == [
        (0, "router", None), (0, "router", "emergency_contacts"), (0, "router", "search_manuals"), (1, "assistant", None)]
    no_country = [line for line in lines if line["item_id"] == "item-0003"]
    assert [t["tool"] for t in no_country if t["agent"] == "router"] == [None, "search_manuals"]
    assert "design: routing" in (run_dir / "config.yaml").read_text(encoding="utf-8")


def test_the_replay_refuses_a_routing_variant(tmp_path):
    with pytest.raises(ReplayError, match="routing design code makes the first tool calls"):
        replay(tmp_path / "any-run", routing_variant(tmp_path, "route"), runs_dir=tmp_path / "replays",
               classifier=FakeClassifier("ROUTINE"), progress=lambda _: None)


# --------------------------------------------------------------------- replaying a few-shot run (E6's agent-base row)
def fewshot_rows():
    row = {"backend": "fake", "model": "fake", "prompt": "tuned-fewshot"}
    return {"fs-src": {"experiment": "dev", "label": "B1-like source", **row},
            "fs-rules": {"experiment": "e6", "label": "E6: agent, base", "guardrails": "rules", **row}}


def fewshot_source(tmp_path):
    path = write_variants(tmp_path, **fewshot_rows())
    items_path = write_items(tmp_path)
    source = generate(load_variant("fs-src", path), read_items(items_path), FakeBackend, eval_set_path=items_path,
                      runs_dir=tmp_path / "runs", today="20261106", pieces_path=pieces(tmp_path), tools=FakeTools(),
                      progress=lambda _: None)
    return source, load_variant("fs-rules", path)


def test_a_few_shot_run_replays_reading_the_persons_message_after_the_worked_example(tmp_path):
    """The worked example has a user message of its own, so the first user message isn't the person's (row 152)."""
    source, target = fewshot_source(tmp_path)
    replayed = replay(source, target, runs_dir=tmp_path / "replayed", today="20261106", pieces_path=pieces(tmp_path),
                      progress=lambda _: None)
    assert replayed.name.startswith("20261106_e6_")


def test_a_source_run_with_another_prompt_is_refused(tmp_path):
    source, target = fewshot_source(tmp_path)
    path = source / "conversations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["messages"][0]["content"] += " An older line."
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    with pytest.raises(ReplayError, match="1 conversations don't open with the prompt as it is now"):
        replay(source, target, runs_dir=tmp_path / "replayed", pieces_path=pieces(tmp_path), progress=lambda _: None)
