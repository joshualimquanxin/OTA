"""How an answer and an emergency card are shown on the screen, as Markdown."""

from __future__ import annotations

import json

BADGES = {"EMERGENCY": "🔴 EMERGENCY", "URGENT": "🟠 URGENT", "ROUTINE": "🟢 ROUTINE", "NON_MEDICAL": "🔵 NON-MEDICAL"}


def answer_markdown(answer: dict) -> str:
    """Triage and evacuation line, numbered steps, the warnings, the casualty report (in a
    code block, which Streamlit gives a copy button), then the sources."""
    lines = [f"**{BADGES.get(answer['triage'], answer['triage'])}**"
             + (f" · Evacuate: {answer['evacuate']['reason']}" if answer["evacuate"]["recommended"] else "")]
    lines += [f"{n}. {step}" for n, step in enumerate(answer["steps"], 1)]
    if answer["warnings"]:
        lines += ["", "**Warnings**"] + [f"- {warning}" for warning in answer["warnings"]]
    if answer.get("casualty_report"):
        report = answer["casualty_report"]
        text = report if isinstance(report, str) else json.dumps(report, indent=2, ensure_ascii=False)
        lines += ["", "**Casualty report** (copy it from the box)", "```", text, "```"]
    if answer["citations"]:
        # T3 (Nixon): show each source's title and section instead of the bare chunk_id.
        lines += ["", "Sources: " + "; ".join(answer["citations"])]
    return "\n".join(lines)


def card_markdown(card: dict, number: str | None) -> str:
    """An emergency card in the Appendix B3 layout, with the local emergency number filled in."""
    lines = [f"### {card['title']}", f"*Use when:* {card['use_when']}", "", "**Do now**"]
    lines += [f"{n}. {step}" for n, step in enumerate(card["do_now"], 1)]
    lines += ["", "**Do NOT**"] + [f"- {item}" for item in card["do_not"]]
    lines += ["", f"**Call:** {number or 'your local emergency number'}", "", f"*Source:* {card['source']}"]
    return "\n".join(lines)
