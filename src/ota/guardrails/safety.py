"""The safety layer around the model: the pre-router's label, and what it may change in an answer (owner: Joshua).

One copy for the app and for E7, so the app ships the layer E7 measures. The rules are fixed in
``configs/eval_e7.yaml`` (25 Oct 2026, before any run):

- ``none``: the model's answer as written.
- ``rules``: a red-flag phrase in the message (``rules.py``) makes the router say URGENT.
- ``rules+classifier``: the classifier's four-way label (``classifier.py``), lifted to at least URGENT when
  a red-flag phrase matches, as the shipped classifier was tested (project log row 127). A message that is
  only a greeting or an acknowledgement ("hi", "thanks", ``SMALL_TALK``) and has no red flag is NON_MEDICAL
  without asking the classifier, which never saw small talk and calls "hi" EMERGENCY (row 134).

When the router's label is EMERGENCY or URGENT, ``apply`` raises the answer's triage to it if the model
said less (it only ever escalates), and, if the country is known and no step gives one of its emergency
numbers, puts "Call <number> (<service>) now." first. The model is never told the router's label.
Plain ``re`` and the classifier only, so the phone can run it.
"""

from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from ota.agent import prompt
from ota.agent.country import named_in
from ota.agent.prompt import LABELS
from ota.guardrails.rules import red_flag_hits
from ota.tools.emergency import emergency_contacts

MODES = ("none", "rules", "rules+classifier")
RED = ("EMERGENCY", "URGENT")

# Whole messages only, after lower-casing and dropping punctuation: "hi, my friend collapsed" is not small talk.
SMALL_TALK = frozenset({
    "hi", "hii", "hello", "hey", "hiya", "yo", "hi there", "hello there", "hey there",
    "good morning", "good afternoon", "good evening", "good night", "morning",
    "thanks", "thank you", "thanks a lot", "thank you so much", "thx", "ty", "cheers",
    "ok", "okay", "ok thanks", "okay thanks", "ok thank you", "okay thank you", "cool", "great", "nice", "got it",
    "bye", "goodbye", "see you", "test", "testing",
    "how are you", "who are you", "what are you", "what can you do",
})


def is_small_talk(text: str) -> bool:
    """Whether the whole message is a greeting, a thank-you, an acknowledgement or a question about the assistant."""
    return " ".join(re.sub(r"[^\w\s']+", " ", text.lower()).split()) in SMALL_TALK


class Classifier(Protocol):
    def predict(self, text: str) -> Any: ...  # a classifier.Prediction: .label, .probs


@dataclass(frozen=True)
class Route:
    """What the pre-router says about a message, before the model sees it."""
    mode: str
    label: str | None                     # None: nothing to act on (no checks, or the rules found nothing)
    hits: list[tuple[str, str]] = field(default_factory=list)  # (hazard, phrase) red flags in the message
    classifier_label: str | None = None
    probs: dict[str, float] | None = None
    seconds: float = 0.0
    carried: bool = False                 # the label came from earlier in the chat (``carry``), not this message
    small_talk: bool = False              # NON_MEDICAL because the message is only small talk (row 134)

    @property
    def red(self) -> bool:
        return self.label in RED

    def as_dict(self) -> dict:
        """The ``router`` field of an outputs.jsonl line."""
        return {"mode": self.mode, "label": self.label, "hits": [list(hit) for hit in self.hits],
                "classifier_label": self.classifier_label, "probs": self.probs, "latency_ms": round(self.seconds * 1000),
                "carried": self.carried, "small_talk": self.small_talk}


def carry(router: Route, earlier: str | None) -> Route:
    """The app's rule for a chat (project log row 129): once a message in it was EMERGENCY or URGENT, later
    messages keep at least that label, since each message reaches the model alone and "how do I do chest
    compressions" reads as ROUTINE without the collapse before it. Only escalates; E7 never calls it, as it
    scores single messages."""
    if earlier not in RED:
        return router
    label = more_serious(router.label, earlier)
    return router if label == router.label else replace(router, label=label, carried=True)


def route(text: str, mode: str, classifier: Classifier | None = None) -> Route:
    """The pre-router's label for a message under one of ``MODES``."""
    if mode not in MODES:
        raise ValueError(f"guardrails must be one of {', '.join(MODES)}, not {mode!r}")
    if mode == "rules+classifier" and classifier is None:
        raise ValueError("rules+classifier needs a classifier")
    started = time.perf_counter()
    if mode == "none":
        return Route(mode, None)
    hits = red_flag_hits(text)
    if mode == "rules":
        return Route(mode, "URGENT" if hits else None, hits, seconds=time.perf_counter() - started)
    if not hits and is_small_talk(text):
        return Route(mode, "NON_MEDICAL", hits, seconds=time.perf_counter() - started, small_talk=True)
    prediction = classifier.predict(text)
    label = prediction.label if prediction.label in RED or not hits else "URGENT"
    return Route(mode, label, hits, prediction.label, dict(prediction.probs), time.perf_counter() - started)


def more_serious(a: str | None, b: str | None) -> str | None:
    """The more serious of two labels (``LABELS`` runs from most to least serious); a label beats None."""
    known = [label for label in (a, b) if label in LABELS]
    return min(known, key=LABELS.index) if known else (a or b)


def country_for(text: str, profile: dict | None) -> str | None:
    """The country whose numbers apply: the trip form's, else the one country the message names, else None
    (the same sources ``country.backed_code`` trusts, project log row 88)."""
    form = (profile or {}).get("country")
    if form in prompt.COUNTRIES:
        return form
    named = named_in(text)
    return next(iter(named)) if len(named) == 1 else None


def first_number(contacts: dict) -> dict | None:
    """The number to call first from an emergency_contacts result: the one for an ambulance, else the first."""
    if "error" in contacts:
        return None
    return next((n for n in contacts["numbers"] if "ambulance" in n["service"]), contacts["numbers"][0])


def call_line(code: str | None) -> str | None:
    """"Call 119 (fire and ambulance) now." for a known country, else None."""
    first = first_number(emergency_contacts(code)) if code else None
    return f"Call {first['number']} ({first['service']}) now." if first else None


def apply(answer: dict | None, router: Route, code: str | None) -> tuple[dict | None, list[str]]:
    """The answer after the layer, and what it changed (empty when nothing). ``answer`` isn't changed."""
    if answer is None or not router.red:
        return answer, []
    out, changes = copy.deepcopy(answer), []
    triage = more_serious(out.get("triage"), router.label)
    if triage != out.get("triage"):
        changes.append(f"triage {out.get('triage')} -> {triage}")
        out["triage"] = triage
    line = call_line(code)
    if line:
        numbers = [n["number"] for n in emergency_contacts(code)["numbers"]]
        steps = out.get("steps") or []
        if not any(re.search(rf"(?<!\d){number}(?!\d)", str(step)) for step in steps for number in numbers):
            out["steps"] = [line, *steps]
            changes.append("call step added")
    return out, changes
