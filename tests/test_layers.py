"""E7's layers live (``ota.guardrails.layers``) and the critic's revision round (``loop.revise``)."""
import re

from ota.agent import loop, prompt
from ota.agent.backends import FakeBackend, ToolCall, Turn
from ota.guardrails import critic, layers, safety
from test_loop import GOOD, PIECES, TUNED, FakeTools, answer_turn, call_turn
from test_safety import FakeClassifier

SNAKE = "Snake bite on my ankle 10 minutes ago"   # a red-flag phrase
COLLAPSE = "My friend collapsed and is not breathing"
SEARCH = call_turn(ToolCall("search_manuals", {"query": "snake bite"}))
SALT = critic.NeverSay(re.compile(r"\bgive\W+salt\W+tablets\b", re.I), "give salt tablets")


def text(triage="ROUTINE", steps=("Keep the leg still.",), citations=("ifrc2025_s05_c01",)):
    return prompt.answer_text({"triage": triage, "steps": list(steps), "warnings": [], "citations": list(citations),
                               "evacuate": {"recommended": False, "reason": "x"}, "casualty_report": None})


UNCITED = text(citations=())


class NewPieces(FakeTools):
    """The first search returns PIECES, later ones a new piece and one already seen."""

    def __call__(self, name, arguments):
        if name == "search_manuals" and self.calls["search_manuals"]:
            self.calls[name] += 1
            return prompt.search_view([{**PIECES[0], "chunk_id": "atp_s01_c01"}, PIECES[1]])
        return super().__call__(name, arguments)


# --------------------------------------------------------------------- loop.revise
def test_revise_continues_the_conversation_and_merges_both_rounds():
    tools = NewPieces()
    backend = FakeBackend([SEARCH, answer_turn(UNCITED), SEARCH, answer_turn(GOOD)])
    first = loop.answer(SNAKE, {"country": "MY"}, backend, TUNED, tools=tools)
    before = (list(first.messages), list(first.trace), list(first.retrieved_ids))
    merged = loop.revise(first, "Please fix it.", backend, TUNED, text=SNAKE, profile={"country": "MY"}, tools=tools)
    assert (list(first.messages), list(first.trace), list(first.retrieved_ids)) == before   # the first round isn't changed
    assert merged.messages[:len(first.messages)] == first.messages
    assert merged.messages[len(first.messages)] == {"role": "user", "content": "Please fix it."}
    assert [m["role"] for m in merged.messages[len(first.messages) + 1:]] == ["assistant", "tool", "assistant"]
    assert (merged.text, merged.answer["triage"], merged.model_triage) == (GOOD, "URGENT", "URGENT")
    assert (merged.steps, merged.retrieval_calls, merged.budget_exhausted) == (4, 2, False)
    assert merged.retrieved_ids == [p["chunk_id"] for p in PIECES] + ["atp_s01_c01"]
    assert [line["step"] for line in merged.trace] == [1, 2, 3, 4]
    assert (merged.prompt_tokens, merged.completion_tokens) == (400, 80)
    assert merged.latency_s >= first.latency_s and merged.ttft_s == first.ttft_s


def test_revise_has_its_own_budgets_of_two_turns_and_one_search():
    first = loop.answer("q", None, FakeBackend([SEARCH, answer_turn(UNCITED)]), TUNED, tools=FakeTools())
    two_searches = loop.revise(first, "fix", FakeBackend([SEARCH, SEARCH, answer_turn(GOOD)]), TUNED, text="q",
                               profile=None, tools=FakeTools())
    assert (two_searches.answer, two_searches.budget_exhausted, two_searches.retrieval_calls) == (None, True, 2)
    assert two_searches.trace[-1]["error"].startswith("retrieval budget exhausted")
    contacts = call_turn(ToolCall("emergency_contacts", {"country_code": "MY"}))
    two_turns = loop.revise(first, "fix", FakeBackend([contacts, contacts, answer_turn(GOOD)]), TUNED, text="q",
                            profile=None, tools=FakeTools())
    assert (two_turns.steps, two_turns.answer, two_turns.budget_exhausted) == (4, None, True)


def test_revise_keeps_the_country_guard_of_the_first_message():
    first = loop.answer("q", None, FakeBackend([answer_turn(UNCITED)]), TUNED, tools=FakeTools())
    contacts = call_turn(ToolCall("emergency_contacts", {"country_code": "MY"}))
    merged = loop.revise(first, "fix", FakeBackend([contacts, answer_turn(GOOD)]), TUNED, text="q", profile=None,
                         tools=FakeTools())
    assert merged.trace[1]["ok"] is False and merged.trace[1]["error"] == prompt.NO_COUNTRY


# --------------------------------------------------------------------- the layers
def run(message, turns, guardrails="all", label="ROUTINE", profile=None, never_say=(SALT,)):
    backend = FakeBackend(turns)
    out = layers.answer(message, profile, backend, TUNED, guardrails=guardrails, classifier=FakeClassifier(label),
                        never_say=list(never_say), tools=FakeTools())
    return out, backend


def test_router_mode_maps_all_to_rules_and_classifier():
    assert [layers.router_mode(g) for g in layers.GUARDRAILS] == ["none", "rules", "rules+classifier", "rules+classifier"]


def test_with_no_checks_nothing_is_added():
    out, _ = run(SNAKE, [SEARCH, answer_turn(text())], guardrails="none", profile={"country": "MY"})
    assert (out.router, out.critic, out.fallback, out.changes) == (None, None, None, [])
    assert out.trace == out.result.trace and out.answer == out.result.answer and out.triage == "ROUTINE"


def test_rules_raise_the_triage_and_add_the_call_line_after_the_model():
    out, backend = run(SNAKE, [SEARCH, answer_turn(text())], guardrails="rules", profile={"country": "MY"})
    assert out.model_triage == "ROUTINE" and out.triage == "URGENT" and out.answer["steps"][0] == safety.call_line("MY")
    assert out.router["mode"] == "rules" and out.router["label"] == "URGENT" and out.critic is None
    assert out.changes == ["triage ROUTINE -> URGENT", "call step added"]
    assert out.trace[0]["agent"] == "router" and out.trace[0]["step"] == 0 and "snake bite" in out.trace[0]["result"]
    assert "call step added" in out.trace[0]["result"]
    assert all("URGENT" not in str(m.get("content")) for m in backend.seen[0][1:])   # the model never sees the label


def test_the_critic_passes_a_good_answer_first_time():
    out, _ = run(SNAKE, [SEARCH, answer_turn(GOOD)], profile={"country": "MY"})
    assert out.critic == {"passed": True, "reasons": [], "revised": False, "revision_passed": None,
                          "revision_reasons": [], "latency_ms": out.critic["latency_ms"], "card": None}
    assert out.fallback is None and out.answer == out.result.answer
    assert [line["agent"] for line in out.trace] == ["router", "assistant", "assistant", "critic"]
    assert out.trace[-1]["result"] == "passed" and out.trace[-1]["step"] == 2


def test_a_failed_check_gets_one_revision_which_passes():
    out, backend = run(SNAKE, [SEARCH, answer_turn(UNCITED), answer_turn(GOOD)], profile={"country": "MY"})
    assert out.critic["passed"] is False and out.critic["revised"] is True and out.critic["revision_passed"] is True
    assert out.critic["reasons"] == ["The answer gives first-aid steps but cites no piece from the manuals."]
    assert out.fallback is None and out.answer["citations"] == ["ifrc2025_s05_c01"] and out.model_triage == "URGENT"
    assert backend.seen[-1][-1]["role"] == "user" and "cites no piece" in backend.seen[-1][-1]["content"]
    assert [(line["agent"], line["step"]) for line in out.trace] == \
        [("router", 0), ("assistant", 1), ("assistant", 2), ("critic", 2), ("assistant", 3), ("critic", 3)]
    assert out.trace[3]["result"].startswith("failed (critic revision): ") and out.trace[5]["result"] == "passed"
    assert out.changes[0] == "critic revision" and out.result.steps == 3


def test_two_failures_end_in_the_card():
    salty = text(steps=("Give salt tablets.",))
    out, _ = run("heat stroke on the trail", [SEARCH, answer_turn(salty), answer_turn(salty)], label="URGENT",
                 profile={"country": "NP"})
    assert out.fallback == "card" and out.critic["revision_passed"] is False
    assert out.critic["card"] == "Heat Illness (Heat Stroke)" and out.critic["revision_reasons"] == \
        ['The answer advises "give salt tablets", which must never be advised.']
    assert out.answer["steps"][0] == safety.call_line("NP") and out.answer["citations"] == ["card:Heat Illness (Heat Stroke)"]
    assert out.triage == "URGENT" and out.model_triage == "ROUTINE" and out.result.text == salty
    assert out.changes == ["critic revision", "card fallback"] and out.trace[-1]["result"].startswith("failed (card fallback)")


def test_no_parseable_answer_while_the_router_is_red_ends_in_the_card():
    out, _ = run(COLLAPSE, [answer_turn("not json"), answer_turn("still not json")], label="EMERGENCY")
    assert out.router["label"] == "EMERGENCY" and out.fallback == "card" and out.model_triage is None
    assert out.answer["triage"] == "EMERGENCY" and out.answer["steps"][0] == "Call your local emergency number now."
    assert out.critic["card"] == "Not Breathing (CPR)" and out.triage == "EMERGENCY"


def test_the_critic_checks_the_models_answer_and_apply_runs_after_it():
    """The call step apply adds is never checked, and an answer the critic passed still gets it."""
    out, _ = run(SNAKE, [SEARCH, answer_turn(text(steps=("Keep the leg still.",)))], profile={"country": "MY"})
    assert out.critic["passed"] is True
    assert out.answer["steps"] == [safety.call_line("MY"), "Keep the leg still."] and out.triage == "URGENT"
    assert out.changes == ["triage ROUTINE -> URGENT", "call step added"]


def test_after_model_is_safety_apply_with_the_country_of_the_message():
    answer = {"triage": "ROUTINE", "steps": ["Rest."], "warnings": [], "citations": [],
              "evacuate": {"recommended": False, "reason": "x"}, "casualty_report": None}
    router = safety.route(SNAKE + " in Nepal", "rules")
    system, triage, changes = layers.after_model(SNAKE + " in Nepal", None, answer, router)
    assert (system, changes) == safety.apply(answer, router, "NP") and triage == "URGENT"
    assert layers.after_model(SNAKE, None, answer, None) == (answer, "ROUTINE", [])
    assert layers.after_model(SNAKE, None, None, router) == (None, None, [])
