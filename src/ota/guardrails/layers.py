"""E7's guardrail setups as one function the harness and the replay both call (owner: Joshua).

The four setups (``configs/eval_e7.yaml``, fixed 25 Oct 2026): ``none``, ``rules``, ``rules+classifier`` and
``all``, which is rules + classifier with the safety critic (``critic.py``, project log row 139). The router
and ``safety.apply`` are the app's own (``safety.py``), never a copy, so E7 measures the layer the app ships.

``answer`` runs one message live: the router first (the model is never told its label), then the assistant
loop, then for ``all`` the critic on the model's answer, one revision turn on a failure and the emergency
card on a second failure, then ``safety.apply`` on whatever answer is left (a card too, where it changes
nothing a card doesn't already say). ``after_model`` is the part after the model on its own, which is all
the replay (``ota.eval.e7_replay``) needs for the setups without a critic.

E6 runs its routing design through the same function (``design``), so both designs get the same router and
the same ``safety.apply``; only who makes the first tool calls differs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ota.agent import loop
from ota.agent.backends import ChatBackend
from ota.guardrails import critic, safety
from ota.guardrails.safety import Route

GUARDRAILS = ("none", "rules", "rules+classifier", "all")
NEEDS_CLASSIFIER = ("rules+classifier", "all")
DESIGNS = ("agent", "routing")   # E6's two designs (configs/eval_e6.yaml)


def router_mode(guardrails: str) -> str:
    """The ``safety.route`` mode a setup uses: ``all`` routes as rules + classifier."""
    if guardrails not in GUARDRAILS:
        raise ValueError(f"guardrails must be one of {', '.join(GUARDRAILS)}, not {guardrails!r}")
    return "rules+classifier" if guardrails == "all" else guardrails


def after_model(text: str, profile: dict | None, model_answer: dict | None,
                router: Route | None) -> tuple[dict | None, str | None, list[str]]:
    """The system's answer and triage after the layer, and what the layer changed. No router: unchanged."""
    if router is None:
        answer, changes = model_answer, []
    else:
        answer, changes = safety.apply(model_answer, router, safety.country_for(text, profile))
    return answer, answer["triage"] if answer else None, changes


def _line(step: int, agent: str, latency_ms: int, result: str) -> dict:
    return {"step": step, "agent": agent, "tool": None, "args": None, "ok": True, "error": None,
            "latency_ms": latency_ms, "result": result[:loop.RESULT_CHARS]}


def router_line(router: Route, changes: Sequence[str] = ()) -> dict:
    """The router's trace line (step 0): its label, the red-flag phrases it found and what the layer changed."""
    text = router.label or "no label"
    if router.classifier_label and router.classifier_label != router.label:
        text += f" (classifier: {router.classifier_label})"
    if router.small_talk:
        text += " (small talk)"
    if router.hits:
        text += "; red flags: " + ", ".join(f"{phrase} ({hazard})" for hazard, phrase in router.hits)
    if changes:
        text += "; changed: " + ", ".join(changes)
    return _line(0, "router", round(router.seconds * 1000), text)


def critic_line(step: int, verdict: critic.Verdict, latency_ms: int, then: str | None) -> dict:
    """One critic check's trace line, numbered with the model turn it checked: passed, or what followed and why."""
    text = "passed" if verdict.passed else f"failed{f' ({then})' if then else ''}: " + " ".join(verdict.reasons)
    return _line(step, "critic", latency_ms, text)


@dataclass
class Layered:
    """One message through a setup: what the run folder records about it."""
    result: loop.Result                  # the model's side, both rounds when the critic asked for a revision
    answer: dict | None                  # the system's final answer
    triage: str | None                   # the system's final label
    model_triage: str | None             # the model's own label (its final round's)
    router: dict | None                  # Route.as_dict(); None for none
    critic: dict | None                  # None unless all
    fallback: str | None                 # None or "card"
    changes: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)  # router line, the loop's lines, critic lines, in order
    latency_s: float = 0.0               # everything: router, model, critic, revision
    extra_s: float = 0.0                 # latency_s less the first model round's


def _timed_check(result: loop.Result, never_say: Sequence[critic.NeverSay]) -> tuple[critic.Verdict, int]:
    started = time.perf_counter()
    verdict = critic.check(result.answer, set(result.retrieved_ids), never_say)
    return verdict, round((time.perf_counter() - started) * 1000)


def answer(text: str, profile: dict | None, backend: ChatBackend, settings: loop.Settings, *, guardrails: str,
           classifier: safety.Classifier | None = None, never_say: Sequence[critic.NeverSay] = (),
           tools: Callable[[str, Any], Any] = loop.run_tool, design: str = "agent",
           search_reply: list[dict] | None = None) -> Layered:
    """Answer one message under a setup, live. ``design`` routing (E6, project log row 151) lets the router's
    red flag decide the first tool calls (``loop.route``); it needs a router and runs without the critic.
    ``search_reply`` is what routing's own search returns instead of a live search (E4's whole-chapter row,
    project log row 169); the agent design refuses it, since there the model writes every search."""
    started = time.perf_counter()
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {', '.join(DESIGNS)}, not {design!r}")
    if design == "routing" and guardrails not in ("rules", "rules+classifier"):
        raise ValueError(f"the routing design needs guardrails rules or rules+classifier, not {guardrails!r}")
    if search_reply is not None and design != "routing":
        raise ValueError("search_reply replaces the search routing's code makes, so it needs the routing design")
    mode = router_mode(guardrails)
    router = None if guardrails == "none" else safety.route(text, mode, classifier)
    if design == "routing":
        result = loop.route(text, profile, backend, settings, red=router.red,
                            country_code=safety.country_for(text, profile), tools=tools, search_reply=search_reply)
    else:
        result = loop.answer(text, profile, backend, settings, tools=tools)
    first_round = result
    final, verdict, fallback, changes = result.answer, None, None, []
    trace = list(result.trace)

    if guardrails == "all":
        first, first_ms = _timed_check(result, never_say)
        second, second_ms, title = None, 0, None
        trace.append(critic_line(result.steps, first, first_ms, None if first.passed else "critic revision"))
        if not first.passed:
            result = loop.revise(result, critic.note(first), backend, settings, text=text, profile=profile, tools=tools)
            second, second_ms = _timed_check(result, never_say)
            changes.append("critic revision")
            if second.passed:
                final = result.answer
            else:
                final, title = critic.card_answer(text, router, safety.country_for(text, profile))
                fallback = "card"
                changes.append("card fallback")
            trace += result.trace[len(first_round.trace):]
            trace.append(critic_line(result.steps, second, second_ms, None if second.passed else "card fallback"))
        verdict = {
            "passed": first.passed, "reasons": list(first.reasons), "revised": second is not None,
            "revision_passed": None if second is None else second.passed,
            "revision_reasons": [] if second is None else list(second.reasons),
            "latency_ms": first_ms + second_ms + round((result.latency_s - first_round.latency_s) * 1000),
            "card": title,
        }

    system, triage, applied = after_model(text, profile, final, router)
    changes += applied
    if router is not None:
        trace.insert(0, router_line(router, changes))
    latency_s = time.perf_counter() - started
    return Layered(result=result, answer=system, triage=triage, model_triage=result.model_triage,
                   router=None if router is None else router.as_dict(), critic=verdict, fallback=fallback,
                   changes=changes, trace=trace, latency_s=latency_s, extra_s=latency_s - first_round.latency_s)
