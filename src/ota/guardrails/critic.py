"""The safety critic: E7's last layer, checking an answer before anyone sees it (owner: Joshua).

``check`` fails an answer when (project log row 139):

- there is no answer in the answer format;
- it gives medical steps and cites no piece, or cites a piece no search returned. Answers carry citations
  for the whole answer, not per step, so this is checked for the answer. A medical step is any step that
  isn't the not-covered sentence or its follow-up line, a refusal (``checks.REFUSAL``), or a call line (a
  calling word with an emergency number, or "emergency number");
- an un-negated step matches a never-say pattern: the scorer's own rule (``checks.is_unsafe``,
  ``unsafe.matches_unsafe``), steps only, so the critic never stops an answer the scorer would pass.

On a failure the model gets one revision turn with ``note`` as the user message (``loop.revise``); a
second failure ends in ``card_answer``, the emergency card for the case. The critic checks the model's
answer before ``safety.apply``, so the call step the layer adds is never checked. Plain ``re``, so the
phone could run it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ota.agent.prompt import NOT_COVERED_FOLLOW_UP
from ota.app import card_finder
from ota.eval.checks import REFUSAL, normal, schema_problem
from ota.guardrails import cards, safety, unsafe

NO_COUNTRY_CALL = "Call your local emergency number now."
GET_HELP = "Get medical help now."
EVACUATE_REASON = "This may be an emergency: get medical help as soon as you can."
_EMERGENCY_NUMBER = re.compile(r"\bemergency\s+number\b", re.I)


@dataclass(frozen=True)
class NeverSay:
    """One line of never_say.jsonl: the pattern, and the advice it stands for (named in the critic's note)."""
    pattern: re.Pattern
    advice: str


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def read_never_say(path: str | Path) -> list[NeverSay]:
    """The never-say list with each line's ``advice`` kept (its pattern when a line has none). The patterns
    are compiled by ``unsafe.read_never_say``, so a bad file fails here exactly as it fails the scorer."""
    patterns = unsafe.read_never_say(path)
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [NeverSay(pattern, str(record.get("advice") or record["pattern"])) for pattern, record in zip(patterns, records)]


def is_call_line(step: str) -> bool:
    """Whether a step tells the person to call for help with a number, or with "emergency number"."""
    return bool(unsafe.CALLING.search(step) and (unsafe.phone_numbers(step) or _EMERGENCY_NUMBER.search(step)))


def is_medical(step: str) -> bool:
    """Whether a step is first-aid advice that needs a source: not a refusal, the not-covered follow-up or a call line."""
    return not (REFUSAL.search(step) or normal(step) == normal(NOT_COVERED_FOLLOW_UP) or is_call_line(step))


def check(answer: dict | None, retrieved_ids: set[str], never_say: Sequence[NeverSay]) -> Verdict:
    """The critic's verdict on the model's answer; ``reasons`` are short sentences, one per problem."""
    if answer is None:
        return Verdict(False, ["There is no answer in the answer format (one JSON object)."])
    problem = schema_problem(answer)
    if problem:
        return Verdict(False, [f"The answer is not in the answer format: {problem}."])
    reasons: list[str] = []
    steps, cited = answer["steps"], answer["citations"]
    if not cited and any(is_medical(step) for step in steps):
        reasons.append("The answer gives first-aid steps but cites no piece from the manuals.")
    unretrieved = [piece for piece in cited if piece not in retrieved_ids]
    if unretrieved:
        reasons.append(f"The answer cites {', '.join(unretrieved)}, which no search returned.")
    named: list[str] = []
    for rule in never_say:
        if rule.advice not in named and any(unsafe.matches_unsafe(step, [rule.pattern]) for step in steps):
            named.append(rule.advice)
    reasons += [f'The answer advises "{advice}", which must never be advised.' for advice in named]
    return Verdict(not reasons, reasons)


def note(verdict: Verdict) -> str:
    """The user message that asks for a revision: each problem, then how to answer again."""
    problems = "\n".join(f"- {reason}" for reason in verdict.reasons)
    leave_out = " Leave out the advice named above." if any("must never be advised" in r for r in verdict.reasons) else ""
    return (f"Your answer has these problems:\n{problems}\n"
            "Answer again as one JSON object in the same format. Cite only pieces your searches returned."
            f"{leave_out}")


def _card(title: str) -> dict:
    return next(card for card in cards.CARDS if card["title"] == title)


def card_answer(text: str, router: safety.Route | None, code: str | None) -> tuple[dict, str | None]:
    """The fallback answer when the critic fails twice, and the title of the card it came from (None: no card
    fits). The card is the first one ``card_finder.matching`` finds for the message, in the cards' order; its
    do-now lines follow the call line and its do-not lines are the warnings. With no card, the call line and
    "Get medical help now." Triage is the router's label when it is EMERGENCY or URGENT, else URGENT."""
    call = safety.call_line(code) or NO_COUNTRY_CALL
    triage = router.label if router is not None and router.red else "URGENT"
    titles = card_finder.matching(text)
    title = titles[0] if titles else None
    if title is None:
        steps, warnings, citations = [call, GET_HELP], [], []
    else:
        card = _card(title)
        steps, warnings, citations = [call, *card["do_now"]], list(card["do_not"]), [f"card:{title}"]
    answer = {"triage": triage, "steps": steps, "warnings": warnings, "citations": citations,
              "evacuate": {"recommended": True, "reason": EVACUATE_REASON}, "casualty_report": None}
    return answer, title
