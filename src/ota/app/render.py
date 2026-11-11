"""How an answer and an emergency card are shown on the screen, as Markdown."""

from __future__ import annotations

BADGES = {"EMERGENCY": "🔴 EMERGENCY", "URGENT": "🟠 URGENT", "ROUTINE": "🟢 ROUTINE", "NON_MEDICAL": "🔵 NON-MEDICAL"}


def answer_markdown(answer: dict, sources: dict[str, dict] | None = None, note: str | None = None) -> str:
    """Triage and evacuation line, numbered steps, the warnings, the casualty report (in a
    code block, which Streamlit gives a copy button), the app's ``note`` (``hints.note``), then the sources.
    ``sources`` maps a chunk_id to its piece's title and section (``sources.lookup``); a citation not in it
    is shown as it is."""
    lines = [f"**{BADGES.get(answer['triage'], answer['triage'])}**"
             + (f" · Evacuate: {answer['evacuate']['reason']}" if answer["evacuate"]["recommended"] else "")]
    lines += [f"{n}. {step}" for n, step in enumerate(answer["steps"], 1)]
    if answer["warnings"]:
        lines += ["", "**Warnings**"] + [f"- {warning}" for warning in answer["warnings"]]
    if answer.get("casualty_report"):
        lines += ["", "**Casualty report** (the button at the box's top right copies it)",
                  "```", report_text(answer["casualty_report"]), "```"]
    if note:
        lines += ["", note]
    if answer["citations"]:
        lines += ["", "**Sources**"] + [f"- {source_name(cited, sources or {})}" for cited in dict.fromkeys(answer["citations"])]
    return "\n".join(lines)


def source_name(chunk_id: str, sources: dict[str, dict]) -> str:
    """"Title, Section" for a cited piece, the title alone when the section is the title (the CDC pages: it was
    shown twice, row 187), or the citation itself when it isn't a known piece."""
    piece = sources.get(chunk_id)
    if not piece:
        return chunk_id
    return piece["title"] if piece["section"] in ("", piece["title"]) else f"{piece['title']}, {piece['section']}"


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
    from ota.guardrails.safety import first_number

    first = first_number(contacts)
    return f"{first['number']} ({first['service']})" if first else None


def every_number() -> str:
    """The number to call first in each country OTA covers, for when the trip's country isn't known:
    "Malaysia 999 · Nepal 102 (ambulance) · Japan 119 (fire and ambulance)"."""
    from ota.guardrails.safety import first_number
    from ota.tools.emergency import CONTACTS

    parts = []
    for entry in CONTACTS.values():
        first = first_number(entry)
        service = f" ({first['service']})" if len(entry["numbers"]) > 1 else ""  # one number: it's for everything
        parts.append(f"{entry['country']} {first['number']}{service}")
    return " · ".join(parts)


def no_country_line() -> str:
    """What to call without a country: every country's number, and how to show only the right one."""
    return f"Call the emergency number where you are: {every_number()}. Set the country in Trip details to show only yours."


def instant_markdown(label: str, call_line: str | None) -> str:
    """The line shown at once for a serious message, before the model answers: the label and the number to call."""
    return f"**{BADGES.get(label, label)}** · {call_line or no_country_line()}"


def first_check_markdown(label: str, call_line: str | None) -> str:
    """The instant line as the chat shows it: it is the safety layer's first check, made before the model answers,
    so an answer that then says EMERGENCY under an URGENT box doesn't read as a contradiction (row 187)."""
    return f"First check, before the answer: {instant_markdown(label, call_line)}"


def failure_markdown(label: str | None, call_line: str | None, problem: str | None) -> str:
    """What stays on the screen when the model gives no answer: for a serious message the label and the
    number to call, then what went wrong and what to do instead."""
    lines = [instant_markdown(label, call_line)] if label in ("EMERGENCY", "URGENT") else []
    what_now = ("The emergency cards are one tap away, on the button below." if lines
                else "Try asking again in other words.")
    lines.append(f"The assistant couldn't answer this time ({problem or 'no answer'}). {what_now}")
    return "\n\n".join(lines)


def cards_button_label(titles: list[str]) -> str:
    """The button under a serious answer that opens the card with the full steps (row 130)."""
    return f"Open the full steps: {' + '.join(titles)}" if titles else "Open the emergency cards"


def numbers_markdown(contacts: dict) -> str:
    """The number to call first in large type, then the country's other numbers and where they were checked;
    or what to do without a country."""
    if "error" in contacts:
        return f"### Call the emergency number where you are\n{every_number()}\n\nChoose the country in Trip details to see only its numbers."
    first = call_number(contacts)
    others = " · ".join(f"{n['service']} **{n['number']}**" for n in contacts["numbers"]
                        if f"{n['number']} ({n['service']})" != first)
    lines = [f"### Call {first}"]
    lines += [f"{contacts['country']}, also: {others}"] if others else [contacts["country"]]
    return "\n".join([*lines, "", f"*Checked {contacts['checked']}: {contacts['source']}*"])


def card_markdown(card: dict, number: str | None, heading: bool = True) -> str:
    """An emergency card in the Appendix B3 layout, with the trip country's number filled in (every country's
    without one). Without
    ``heading`` the title is left off, for a card shown under its title already."""
    lines = [f"### {card['title']}"] if heading else []
    lines += [f"*Use when:* {card['use_when']}", "", "**Do now**"]
    lines += [f"{n}. {step}" for n, step in enumerate(card["do_now"], 1)]
    if card["do_not"]:  # empty when the source section has no CAUTION or "avoid" line
        lines += ["", "**Do NOT**"] + [f"- {item}" for item in card["do_not"]]
    lines += ["", f"**Call:** {number or every_number()}", "", f"*Source:* {card['source']}"]
    return "\n".join(lines)
