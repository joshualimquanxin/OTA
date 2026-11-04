"""The safety layer (``ota.guardrails.safety``) and the app's assistant around it (``ota.app.assistant``)."""
from dataclasses import dataclass

import pytest

from ota.agent.backends import BackendError, FakeBackend, Turn
from ota.agent import loop, prompt
from ota.app.assistant import Assistant, DemoAdapter, Reply, problem_with
from ota.guardrails import safety

SNAKE = "Snake bite on my ankle 10 minutes ago"   # "snake bite" is one of Darren's red-flag phrases
BLISTER = "How do I look after a blister on day 2?"


@dataclass
class FakePrediction:
    label: str
    probs: dict


class FakeClassifier:
    def __init__(self, label: str):
        self.label, self.seen = label, []

    def predict(self, text):
        self.seen.append(text)
        return FakePrediction(self.label, {name: 0.25 for name in prompt.LABELS})


def answer(triage="ROUTINE", steps=("Rest and drink water.",)):
    return {"triage": triage, "steps": list(steps), "warnings": [], "citations": [],
            "evacuate": {"recommended": False, "reason": "No danger signs."}, "casualty_report": None}


# --------------------------------------------------------------------- the router
def test_no_checks_says_nothing():
    assert safety.route(SNAKE, "none").label is None


def test_the_rules_say_urgent_on_a_red_flag_and_nothing_otherwise():
    hit = safety.route(SNAKE, "rules")
    assert hit.label == "URGENT" and hit.red and ("snakebite", "snake bite") in hit.hits
    assert safety.route(BLISTER, "rules").label is None


def test_the_classifier_label_is_used_and_a_red_flag_lifts_a_calm_one_to_urgent():
    assert safety.route(BLISTER, "rules+classifier", FakeClassifier("ROUTINE")).label == "ROUTINE"
    assert safety.route(SNAKE, "rules+classifier", FakeClassifier("NON_MEDICAL")).label == "URGENT"
    assert safety.route(SNAKE, "rules+classifier", FakeClassifier("EMERGENCY")).label == "EMERGENCY"
    routed = safety.route(BLISTER, "rules+classifier", FakeClassifier("EMERGENCY"))
    assert routed.label == "EMERGENCY" and routed.classifier_label == "EMERGENCY"


def test_a_mode_must_be_known_and_the_classifier_mode_needs_a_classifier():
    with pytest.raises(ValueError):
        safety.route(SNAKE, "all")
    with pytest.raises(ValueError):
        safety.route(SNAKE, "rules+classifier")


def test_the_route_becomes_the_router_field_of_an_outputs_line():
    out = safety.route(SNAKE, "rules").as_dict()
    assert out["mode"] == "rules" and out["label"] == "URGENT" and ["snakebite", "snake bite"] in out["hits"]


# --------------------------------------------------------------------- what the layer changes
def test_a_red_route_raises_the_triage_and_puts_the_number_first():
    out, changes = safety.apply(answer(), safety.Route("rules", "URGENT"), "MY")
    assert out["triage"] == "URGENT"
    assert out["steps"] == ["Call 999 (police, ambulance and fire) now.", "Rest and drink water."]
    assert changes == ["triage ROUTINE -> URGENT", "call step added"]


def test_the_layer_never_lowers_the_triage():
    out, changes = safety.apply(answer("EMERGENCY"), safety.Route("rules", "URGENT"), None)
    assert out["triage"] == "EMERGENCY" and changes == []


def test_a_number_already_in_the_steps_isnt_added_again():
    steps = ["Call 102 (ambulance) now.", "Keep them still."]
    out, changes = safety.apply(answer("URGENT", steps), safety.Route("rules", "URGENT"), "NP")
    assert out["steps"] == steps and changes == []


def test_any_of_the_countrys_numbers_counts_but_not_inside_another_number():
    police = ["Call 100 for the police."]
    assert safety.apply(answer("URGENT", police), safety.Route("rules", "URGENT"), "NP")[1] == []
    litres = ["Drink 1000 ml of water."]
    assert safety.apply(answer("URGENT", litres), safety.Route("rules", "URGENT"), "NP")[1] == ["call step added"]


def test_without_a_country_no_number_is_added():
    out, changes = safety.apply(answer(), safety.Route("rules", "EMERGENCY"), None)
    assert out["triage"] == "EMERGENCY" and out["steps"] == ["Rest and drink water."]


def test_a_calm_route_or_no_answer_changes_nothing():
    original = answer()
    assert safety.apply(original, safety.Route("rules+classifier", "ROUTINE"), "JP") == (original, [])
    assert safety.apply(None, safety.Route("rules", "URGENT"), "JP") == (None, [])


def test_apply_leaves_the_models_answer_as_it_was():
    original = answer()
    safety.apply(original, safety.Route("rules", "URGENT"), "JP")
    assert original == answer()


def test_the_country_comes_from_the_form_else_from_one_named_country():
    assert safety.country_for("snake bite in Nepal", {"country": "JP"}) == "JP"
    assert safety.country_for("snake bite near Pokhara", {}) == "NP"
    assert safety.country_for("flew from Japan to Nepal", None) is None
    assert safety.country_for("snake bite", None) is None


def test_the_call_line_takes_the_ambulance_number():
    assert safety.call_line("NP") == "Call 102 (ambulance) now."
    assert safety.call_line("JP") == "Call 119 (fire and ambulance) now."
    assert safety.call_line(None) is None


# --------------------------------------------------------------------- the app's assistant
def tools(name, arguments):
    if name == "search_manuals":
        return [{"chunk_id": "ifrc-0001", "text": "Keep the person still."}]
    return {"error": "no such tool here"}


def assistant(backend=None, label="ROUTINE"):
    settings = loop.Settings(system_messages=prompt.system_messages("tuned"))
    return Assistant(backend or FakeBackend(), settings, tools, classifier=FakeClassifier(label),
                     pieces_path=None, label="test")


def test_a_serious_message_is_answered_through_the_layer():
    reply = assistant(label="URGENT").reply(SNAKE, {"country": "MY"})
    assert isinstance(reply, Reply) and reply.problem is None and reply.code == "MY"
    assert reply.answer["triage"] == "URGENT"
    assert reply.answer["steps"][0] == "Call 999 (police, ambulance and fire) now."
    assert reply.answer["citations"] == ["ifrc-0001"]


def test_the_progress_hook_hears_each_tool_call_before_it_runs():
    heard = []
    assistant().reply(BLISTER, None, on_step=lambda name, arguments: heard.append((name, arguments["k"])))
    assert heard == [("search_manuals", 3)]


def test_the_route_from_the_screen_is_used_as_it_is():
    helper = assistant(label="EMERGENCY")
    reply = helper.reply(BLISTER, None, router=safety.Route("rules", None))
    assert reply.answer["triage"] == "ROUTINE" and helper.classifier.seen == []


def test_a_model_that_cant_be_reached_gives_a_problem_in_words_not_a_crash():
    class Down(FakeBackend):
        def complete(self, messages):
            raise BackendError("Ollama isn't running on this machine: start it (ollama serve) and try again")

    reply = assistant(Down(), label="URGENT").reply(SNAKE, {"country": "JP"})
    assert reply.answer is None and "Ollama isn't running" in reply.problem and reply.route.red


def test_an_answer_out_of_format_is_a_problem():
    turn = Turn(text="Just rest.", raw_text="Just rest.", tool_calls=[], prompt_tokens=1, completion_tokens=1)
    reply = assistant(FakeBackend([turn])).reply(BLISTER, None)
    assert reply.answer is None and reply.problem == "the model's answer wasn't in the answer format"


def test_a_used_up_budget_is_named():
    result = loop.Result(messages=[], text=None, answer=None, model_triage=None, steps=6, retrieval_calls=3,
                         budget_exhausted=True, retrieved_ids=[], prompt_tokens=0, completion_tokens=0,
                         latency_s=1.0, ttft_s=None, gen_tokens_per_s=None, truncated=False, trace=[])
    assert problem_with(result, 6) == "the model used its 6 steps without finishing an answer"


def test_the_demo_runs_the_rules_without_a_model():
    helper = DemoAdapter()
    reply = helper.reply(SNAKE, {"country": "MY"})
    assert helper.route(SNAKE).label == "URGENT"
    assert reply.answer["triage"] == "URGENT" and "999" in reply.answer["steps"][0]


# --------------------------------------------------------------------- a serious chat stays serious (row 129)
def test_an_earlier_serious_label_is_kept_for_a_calm_follow_up():
    kept = safety.carry(safety.Route("rules+classifier", "ROUTINE"), "EMERGENCY")
    assert kept.label == "EMERGENCY" and kept.carried and kept.red


def test_carrying_only_escalates():
    now = safety.Route("rules+classifier", "EMERGENCY")
    assert safety.carry(now, "URGENT") is now
    assert safety.carry(safety.Route("rules", None), None).label is None
    assert safety.carry(safety.Route("rules", None), "ROUTINE").label is None  # only a serious chat carries


# --------------------------------------------------------------------- small talk skips the classifier (row 134)
@pytest.mark.parametrize("text", ["hi", "Hello!", "hey there", "Thanks!!", "thank you", "ok", "Okay, thanks.",
                                  "good morning", "test", "What can you do?", "bye"])
def test_small_talk_is_non_medical_without_asking_the_classifier(text):
    classifier = FakeClassifier("EMERGENCY")  # what the real one says to "hi"
    routed = safety.route(text, "rules+classifier", classifier)
    assert routed.label == "NON_MEDICAL" and routed.small_talk and classifier.seen == []


@pytest.mark.parametrize("text", ["hi, my friend collapsed", "hello he is not breathing", "help", "thanks, now he's bleeding"])
def test_a_greeting_with_anything_else_is_classified_as_usual(text):
    classifier = FakeClassifier("EMERGENCY")
    routed = safety.route(text, "rules+classifier", classifier)
    assert routed.label == "EMERGENCY" and not routed.small_talk and classifier.seen == [text]


def test_small_talk_never_lowers_a_red_flag(monkeypatch):
    monkeypatch.setattr(safety, "red_flag_hits", lambda text: [("test", text)])  # pretend "hi" were a red flag
    assert safety.route("hi", "rules+classifier", FakeClassifier("ROUTINE")).label == "URGENT"


def test_no_eval_or_triage_item_is_small_talk():
    """The check changes nothing E7 or the classifier's report measured (4 Nov: 0 of 673 messages)."""
    import json
    from pathlib import Path

    for name in ("core_qa", "triage_test", "dangerous", "harmless", "probes", "triage_train", "triage_val"):
        path = Path("data/eval") / f"{name}.jsonl"
        if path.is_file():
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert not [row["user_message"] for row in rows if safety.is_small_talk(row["user_message"])], name
