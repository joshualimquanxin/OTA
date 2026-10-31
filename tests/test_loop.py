import json
from collections import Counter

import pytest

from ota.agent import prompt
from ota.agent.backends import FakeBackend, ToolCall, Turn
from ota.agent.loop import Settings, answer, short_result
from ota.eval import checks
from ota.tools.emergency import emergency_contacts


def test_an_empty_search_result_is_traced_as_no_pieces():
    assert short_result("search_manuals", []) == "no pieces"

# The three pieces every fake search returns, with the keys a pieces file has.
PIECES = [
    {"chunk_id": f"ifrc2025_s05_c0{n}", "source_id": "ifrc2025",
     "title": "International First Aid, Resuscitation and Education Guidelines 2025",
     "section": "Snakebites", "char_start": 100 * (n - 1), "char_end": 100 * n, "country": None,
     "text": f"Line {n} of the snakebite steps."}
    for n in (1, 2, 3)
]


class FakeTools:
    """Stands in for registry.run_tool: fixed replies, and a count of calls per tool."""

    def __init__(self) -> None:
        self.calls: Counter = Counter()

    def __call__(self, name, arguments):
        self.calls[name] += 1
        if name == "search_manuals":
            return prompt.search_view(PIECES)
        if name == "emergency_contacts":
            return emergency_contacts("MY")
        if name == "heat_index":
            return {"heat_index_c": 48.1, "risk": "danger"} if "rh" in arguments else {"error": "heat_index needs rh."}
        raise AssertionError(f"the test didn't expect a {name} call")


def call_turn(*calls: ToolCall) -> Turn:
    """A model turn that only calls tools, written the way Qwen3 writes the calls."""
    blocks = [f"<tool_call>\n{json.dumps({'name': c.name, 'arguments': c.arguments}, ensure_ascii=False)}\n</tool_call>"
              for c in calls]
    return Turn(text="", raw_text="\n".join(blocks), tool_calls=list(calls), prompt_tokens=100, completion_tokens=20)


def answer_turn(text: str) -> Turn:
    """A model turn with no tool calls: its text is the answer."""
    return Turn(text=text, raw_text=text, tool_calls=[], prompt_tokens=100, completion_tokens=20)


TUNED = Settings(system_messages=prompt.system_messages("tuned"))
GOOD = prompt.answer_text({"triage": "URGENT", "steps": ["Call 999 now.", "Keep still."], "warnings": [],
                           "citations": ["ifrc2025_s05_c01"], "evacuate": {"recommended": True, "reason": "x"},
                           "casualty_report": None})


def test_a_search_then_an_answer_gives_the_training_shapes_and_two_trace_lines():
    backend = FakeBackend([call_turn(ToolCall("search_manuals", {"query": "snake bite", "k": 3})), answer_turn(GOOD)])
    result = answer("Snake bit my friend", {"country": "MY"}, backend, TUNED, tools=FakeTools())
    assert [m["role"] for m in result.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert result.messages[1]["content"].startswith("Trip details: Malaysia (MY).")
    assert result.messages[2] == {"role": "assistant", "content": "",
                                  "tool_calls": [prompt.tool_call("search_manuals", {"query": "snake bite", "k": 3})]}
    assert result.messages[3]["name"] == "search_manuals" and result.messages[4]["content"] == GOOD
    assert (result.steps, result.retrieval_calls, result.budget_exhausted) == (2, 1, False)
    assert result.retrieved_ids == ["ifrc2025_s05_c01", "ifrc2025_s05_c02", "ifrc2025_s05_c03"]
    assert result.answer["triage"] == "URGENT" and result.model_triage == "URGENT"
    assert [(t["step"], t["tool"], t["ok"]) for t in result.trace] == [(1, "search_manuals", True), (2, None, True)]
    assert result.trace[0]["result"].startswith("3 pieces: ifrc2025_s05_c01") and result.trace[1]["result"] == GOOD[:400]
    assert (result.prompt_tokens, result.completion_tokens) == (200, 40) and result.gen_tokens_per_s is None


def test_two_calls_in_one_turn_get_two_tool_replies_in_call_order():
    backend = FakeBackend([call_turn(ToolCall("emergency_contacts", {"country_code": "MY"}),
                                     ToolCall("search_manuals", {"query": "x"})), answer_turn(GOOD)])
    result = answer("help", {"country": "MY"}, backend, TUNED, tools=FakeTools())
    assert [m.get("name") for m in result.messages[3:5]] == ["emergency_contacts", "search_manuals"]
    assert "999" in result.trace[0]["result"] and result.trace[0]["tool"] == "emergency_contacts"


def test_a_fourth_search_is_not_run_and_the_item_is_budget_exhausted():
    search = call_turn(ToolCall("search_manuals", {"query": "x"}))
    tools = FakeTools()
    result = answer("q", None, FakeBackend([search, search, search, search, answer_turn(GOOD)]), TUNED, tools=tools)
    assert (result.steps, result.retrieval_calls, result.budget_exhausted, result.answer, result.text) == (4, 3, True, None, None)
    assert tools.calls["search_manuals"] == 3 and result.trace[-1]["error"].startswith("retrieval budget exhausted")


def test_a_broken_search_never_runs_so_it_does_not_count_against_the_search_budget():
    search = call_turn(ToolCall("search_manuals", {"query": "x"}))
    broken = ToolCall("search_manuals", None, error="the tool call isn't valid JSON: x",
                      raw='{"name": "search_manuals", "arguments": {"query": }')
    mixed = Turn(text="", raw_text="...", tool_calls=[broken, ToolCall("search_manuals", {"query": "y"})],
                 prompt_tokens=100, completion_tokens=20)
    tools = FakeTools()
    result = answer("q", None, FakeBackend([search, search, mixed, answer_turn(GOOD)]), TUNED, tools=tools)
    assert (result.budget_exhausted, result.retrieval_calls, tools.calls["search_manuals"]) == (False, 3, 3)
    assert result.answer["triage"] == "URGENT"
    assert [(t["step"], t["tool"], t["ok"]) for t in result.trace[2:4]] == [(3, "search_manuals", False), (3, "search_manuals", True)]


def test_six_turns_without_an_answer_exhaust_the_budget():
    heat = call_turn(ToolCall("heat_index", {"temp_c": 33, "rh": 80}))
    result = answer("q", None, FakeBackend([heat] * 7), TUNED, tools=FakeTools())
    assert (result.steps, result.budget_exhausted, result.answer) == (6, True, None)


def test_a_broken_call_is_traced_under_its_name_and_the_model_sees_the_error():
    broken = Turn(text="", raw_text="...", tool_calls=[ToolCall("heat_index", None, error="the tool call isn't valid JSON: x",
                                                                raw='{"name": "heat_index", "arguments": {"temp_c": 33, }')])
    backend = FakeBackend([broken, call_turn(ToolCall("heat_index", {"temp_c": 33, "rh": 80})), answer_turn(GOOD)])
    result = answer("q", None, backend, TUNED, tools=FakeTools())
    first, second = result.trace[0], result.trace[1]
    assert (first["tool"], first["ok"], first["args"]) == ("heat_index", False, {"raw": '{"name": "heat_index", "arguments": {"temp_c": 33, }'})
    assert json.loads(result.messages[3]["content"]) == {"error": "the tool call isn't valid JSON: x"}
    assert (second["tool"], second["ok"]) == ("heat_index", True)
    assert checks.tool_call_counts(result.trace) == (1, 2) and checks._unrecovered_tool(result.trace) is False


def test_a_call_with_no_readable_name_is_traced_as_unknown():
    nameless = Turn(text="", raw_text="...", tool_calls=[ToolCall(None, None, error="the tool call has no arguments object", raw="?")])
    result = answer("q", None, FakeBackend([nameless, answer_turn(GOOD)]), TUNED, tools=FakeTools())
    assert result.trace[0]["tool"] == "unknown" and result.messages[2]["tool_calls"][0]["function"]["name"] == "unknown"


def test_a_tool_that_returns_an_error_is_a_failed_call_the_model_can_retry():
    backend = FakeBackend([call_turn(ToolCall("heat_index", {"temp_c": 33})),
                           call_turn(ToolCall("heat_index", {"temp_c": 33, "rh": 80})), answer_turn(GOOD)])
    result = answer("q", None, backend, TUNED, tools=FakeTools())
    assert [t["ok"] for t in result.trace] == [False, True, True] and result.trace[0]["result"] == "heat_index needs rh."


def test_prose_around_the_json_is_not_an_answer():
    result = answer("q", None, FakeBackend([answer_turn("Here is my answer:\n" + GOOD)]), TUNED, tools=FakeTools())
    assert result.answer is None and result.text.startswith("Here is my answer") and result.model_triage is None


def test_retrieved_ids_keep_first_appearances_only():
    search = call_turn(ToolCall("search_manuals", {"query": "x"}))
    result = answer("q", None, FakeBackend([search, search, answer_turn(GOOD)]), TUNED, tools=FakeTools())
    assert result.retrieved_ids == ["ifrc2025_s05_c01", "ifrc2025_s05_c02", "ifrc2025_s05_c03"] and result.retrieval_calls == 2


def test_timings_come_from_the_turns():
    turns = [call_turn(ToolCall("search_manuals", {"query": "x"})), answer_turn(GOOD)]
    for turn, ttft, gen in zip(turns, (2.0, 1.5), (4.0, 6.0)):
        turn.ttft_s, turn.gen_s, turn.completion_tokens = ttft, gen, 100
    result = answer("q", None, FakeBackend(turns), TUNED, tools=FakeTools())
    assert result.ttft_s == 2.0 and result.gen_tokens_per_s == pytest.approx(200 / 10.0) and result.latency_s >= 0


def test_the_plain_style_puts_the_plain_prompt_first():
    result = answer("q", None, FakeBackend([answer_turn(GOOD)]), Settings(system_messages=prompt.system_messages("plain")),
                    tools=FakeTools())
    assert result.messages[0]["content"] == prompt.PLAIN_SYSTEM_PROMPT


class RealContacts(FakeTools):
    """FakeTools with the real table, so a test sees which country's numbers came back."""

    def __call__(self, name, arguments):
        self.calls[name] += 1
        return emergency_contacts(arguments["country_code"])


def contacts_turn(code: str) -> Turn:
    return call_turn(ToolCall(name="emergency_contacts", arguments={"country_code": code}, raw=""))


def contacts_reply(result) -> dict:
    return json.loads(next(m for m in result.messages if m["role"] == "tool")["content"])


def test_a_guessed_country_gets_no_number_and_the_model_is_told_to_say_local():
    tools = RealContacts()
    result = answer("My sister fainted", None, FakeBackend([contacts_turn("MY"), answer_turn(GOOD)]), TUNED, tools=tools)
    assert contacts_reply(result) == {"error": prompt.NO_COUNTRY}
    assert tools.calls["emergency_contacts"] == 0


def test_a_refused_guess_is_a_failed_call_in_the_trace_under_the_models_arguments():
    result = answer("My sister fainted", None, FakeBackend([contacts_turn("MY"), answer_turn(GOOD)]), TUNED, tools=RealContacts())
    line = result.trace[0]
    assert (line["ok"], line["args"], line["error"]) == (False, {"country_code": "MY"}, prompt.NO_COUNTRY)


def test_a_guess_against_the_form_gets_the_forms_numbers():
    backend = FakeBackend([contacts_turn("MY"), answer_turn(GOOD)])
    result = answer("My head hurts", {"country": "NP"}, backend, TUNED, tools=RealContacts())
    assert contacts_reply(result)["country_code"] == "NP"


def test_a_country_from_the_form_goes_through_unchanged():
    backend = FakeBackend([contacts_turn("JP"), answer_turn(GOOD)])
    result = answer("My head hurts", {"country": "JP"}, backend, TUNED, tools=RealContacts())
    assert contacts_reply(result)["country_code"] == "JP"


def test_a_country_we_have_no_numbers_for_still_gets_the_tools_own_error():
    result = answer("We are in Taiwan", None, FakeBackend([contacts_turn("TW"), answer_turn(GOOD)]), TUNED, tools=RealContacts())
    assert "No emergency numbers for TW" in contacts_reply(result)["error"]


def test_a_country_code_of_the_wrong_type_gets_the_argument_check_not_a_crash():
    call = ToolCall(name="emergency_contacts", arguments={"country_code": ["MY"]}, raw="")
    result = answer("My sister fainted", None, FakeBackend([call_turn(call), answer_turn(GOOD)]), TUNED)
    assert "country_code should be a string" in contacts_reply(result)["error"]
