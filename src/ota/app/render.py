"""How an answer and an emergency card are shown on the screen, as Markdown."""

from __future__ import annotations

BADGES = {"EMERGENCY": "🔴 EMERGENCY", "URGENT": "🟠 URGENT", "ROUTINE": "🟢 ROUTINE", "NON_MEDICAL": "🔵 NON-MEDICAL"}


def answer_markdown(answer: dict, sources: dict[str, dict] | None = None) -> str:
    """Triage and evacuation line, numbered steps, the warnings, the casualty report (in a
    code block, which Streamlit gives a copy button), then the sources. ``sources`` maps a
    chunk_id to its piece's title and section (``sources.lookup``); a citation not in it is shown as it is."""
    lines = [f"**{BADGES.get(answer['triage'], answer['triage'])}**"
             + (f" · Evacuate: {answer['evacuate']['reason']}" if answer["evacuate"]["recommended"] else "")]
    lines += [f"{n}. {step}" for n, step in enumerate(answer["steps"], 1)]
    if answer["warnings"]:
        lines += ["", "**Warnings**"] + [f"- {warning}" for warning in answer["warnings"]]
    if answer.get("casualty_report"):
        lines += ["", "**Casualty report** (the button at the box's top right copies it)",
                  "```", report_text(answer["casualty_report"]), "```"]
    if answer["citations"]:
        lines += ["", "**Sources**"] + [f"- {source_name(cited, sources or {})}" for cited in dict.fromkeys(answer["citations"])]
    return "\n".join(lines)


def source_name(chunk_id: str, sources: dict[str, dict]) -> str:
    """"Title, Section" for a cited piece, or the citation itself when it isn't a known piece."""
    piece = sources.get(chunk_id)
    return f"{piece['title']}, {piece['section']}" if piece else chunk_id


REPORT_LINES = [("time_of_incident", "Time"), ("mechanism", "What happened"), ("injuries_or_illness", "Injuries or illness"),
                ("signs", "Signs"), ("treatment_given", "Treatment given"), ("location", "Location"),
                ("group_size", "Group size"), ("needs", "Needs")]


def report_text(report: dict | str) -> str:
    """The casualty report as plain lines to copy into a message or read out on a call. The
    casualty_report tool's result ({"report", "text"}) gives its SMS line first, then the full report."""
    if isinstance(report, str):
        return report
    if "report" in report:
        full = report_text(report["report"])
        return f"{report['text']}\n\n{full}" if report.get("text") else full
    lines = []
    for key, label in REPORT_LINES:
        value = report.get(key)
        if value in (None, "", []):
            continue
        if key == "signs":
            value = ", ".join(f"{part} {value[part]}" for part in ("conscious", "breathing") if value.get(part))
            value += f" ({report['signs']['notes']})" if report["signs"].get("notes") else ""
        elif key == "treatment_given":
            value = "; ".join(value)
        elif key == "location":
            gps = f" (GPS {value['lat']:.5f}, {value['lon']:.5f})" if value.get("lat") is not None else ""
            value = f"{value.get('description') or ''}{gps}".strip()
        lines.append(f"{label}: {value}")
    return "\n".join(lines)


def call_number(contacts: dict) -> str | None:
    """The number to call first from an emergency_contacts result, e.g. "102 (ambulance)"; None after an error."""
    if "error" in contacts:
        return None
    first = next((n for n in contacts["numbers"] if "ambulance" in n["service"]), contacts["numbers"][0])
    return f"{first['number']} ({first['service']})"


def numbers_markdown(contacts: dict) -> str:
    """The number to call first in large type, then the country's other numbers and where they were checked;
    or what to do without a country."""
    if "error" in contacts:
        return "### Call your local emergency number\nChoose the country in Trip details to see its numbers."
    first = call_number(contacts)
    others = " · ".join(f"{n['service']} **{n['number']}**" for n in contacts["numbers"]
                        if f"{n['number']} ({n['service']})" != first)
    lines = [f"### Call {first}"]
    lines += [f"{contacts['country']}, also: {others}"] if others else [contacts["country"]]
    return "\n".join([*lines, "", f"*Checked {contacts['checked']}: {contacts['source']}*"])


def card_markdown(card: dict, number: str | None, heading: bool = True) -> str:
    """An emergency card in the Appendix B3 layout, with the local emergency number filled in. Without
    ``heading`` the title is left off, for a card shown under its title already."""
    lines = [f"### {card['title']}"] if heading else []
    lines += [f"*Use when:* {card['use_when']}", "", "**Do now**"]
    lines += [f"{n}. {step}" for n, step in enumerate(card["do_now"], 1)]
    lines += ["", "**Do NOT**"] + [f"- {item}" for item in card["do_not"]]
    lines += ["", f"**Call:** {number or 'your local emergency number'}", "", f"*Source:* {card['source']}"]
    return "\n".join(lines)
