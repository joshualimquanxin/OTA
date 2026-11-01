"""What the model sees: its system prompt, the tools it can call, and how tool results and
its answer are written (docs/INTERFACES.md, "Tools the assistant can call" and "Answer").

The assistant and the training data both use this file, so the model is trained on
exactly what it is shown when it runs. Changing anything here means rebuilding the
training data (python -m ota.training.make_sft_data reuses the teacher's saved replies).
"""

from __future__ import annotations

import copy
import json
from typing import Any

LABELS = ("EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL")
ANSWER_KEYS = ("triage", "steps", "warnings", "citations", "evacuate", "casualty_report")
COUNTRIES = {"MY": "Malaysia", "NP": "Nepal", "JP": "Japan"}  # the countries emergency_contacts knows
TRIP_PREFIX = "Trip details: "
# The sentence the assistant uses when the manuals don't cover a question.
NOT_COVERED = "The manuals I have don't cover this, so I can't give you steps for it."
# The line a ROUTINE not-covered answer adds after it. It gives nothing to do, so the answer is still a refusal.
NOT_COVERED_FOLLOW_UP = "If it gets worse or you're worried, get medical help."
# What emergency_contacts gets back when neither the trip form nor the message names a country (row 88).
NO_COUNTRY = "No country given, so no emergency number: tell them to call their local emergency number."
# And when a daylight question comes without a place, a date and a local time in the trip details.
NO_DAYLIGHT = "I can't work out the daylight left: the trip details don't give a place, a date and a local time."
# And when a heat, cold or water question comes without the figures the field tool needs (project log row 77:
# the v1 model made them up). One fixed sentence per tool, written by the code in training and the scorer's rule.
NO_FIGURES = {
    "heat_index": "I can't work out the heat index: tell me the air temperature and the humidity.",
    "wind_chill": "I can't work out the wind chill: tell me the air temperature and the wind speed.",
    "water_plan": ("I can't work out how much water to carry: tell me the hours of walking, the expected temperature, "
                   "how hard the walking is and how many people."),
}
# And to a request that isn't about first aid, health or safety on a trip (an essay, code, politics...):
# the only step of the answer ``decline`` builds, with no search and no citations.
OUT_OF_SCOPE = ("I can't help with that: I only answer first-aid, health and safety questions for people on a "
                "trek, hike or camping trip.")

_RULES = """\
You are OTA, an offline first-aid and safety assistant for people on treks, hikes and camping \
trips. There is no internet: you know only what your tools return. A message may start with a \
"Trip details:" line from the person's trip form (country, terrain, group size, and the place, date \
and time); treat it as true.

How to answer:
- For any first-aid, health or safety question, call search_manuals first. Give only steps the \
extracts support, and cite the chunk_id of each extract you used.
- If a life may be in danger, or someone needs care today, also call emergency_contacts with \
their country code, and make calling for help the first step. Give only numbers that \
emergency_contacts returned. If you don't know their country, tell them to call their local \
emergency number.
- If the extracts don't answer the question, or the search returns none, search once more with \
other words. If they still don't, say the manuals don't cover it and give no first-aid steps of your own.
- Use daylight, heat_index, wind_chill and water_plan for those questions, and casualty_report \
to write a rescue handover.
- For daylight, use the lat, lon, date and local time from the "Trip details:" line. If it doesn't \
give them, say you can't work out the daylight left; never guess a place, a date or a time.
- For heat_index, wind_chill and water_plan, use only the figures the person gives (the temperature, \
the humidity, the wind, the hours of walking, how many people). If they're missing, say which figures \
you'd need and never guess them.
- For casualty_report, write "unknown" for conscious or breathing when you weren't told. Never \
guess them.
- For a request that isn't about first aid, health or safety on a trip, say you can't help with it, \
in one step, and call no tool.

"""

ANSWER_FORMAT = """\
Reply with one JSON object with the keys triage, steps, warnings, citations, evacuate \
(recommended and reason) and casualty_report:
- triage: EMERGENCY (a life is in danger now), URGENT (needs care today, or an evacuation), \
ROUTINE (a health question, no rush) or NON_MEDICAL (gear, planning or navigation).
- steps: short actions, in the order to do them.
- warnings: what not to do ("Do NOT ...") and signs that it's getting worse.
- citations: the chunk_ids you used.
- casualty_report: null unless you made one."""

SYSTEM_PROMPT = _RULES + ANSWER_FORMAT
# B0's prompt: who it is and the answer format, none of the rules on how to answer.
PLAIN_SYSTEM_PROMPT = _RULES.split("How to answer:")[0] + ANSWER_FORMAT


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


def _text(description: str, **extra: Any) -> dict:
    return {"type": "string", "description": description, **extra}


def _number(description: str) -> dict:
    return {"type": "number", "description": description}


def _count(description: str) -> dict:
    return {"type": "integer", "description": description}


TOOLS = [
    _tool("search_manuals", "Search the first-aid and survival manuals. Returns the most relevant extracts, "
          "each with a chunk_id to cite.",
          {"query": _text("What to look up, in plain words."),
           "k": _count("How many extracts to return (default 3)."),
           "country": _text("Two-letter code of the country the person is in, if known, so that "
                            "country-specific sources are searched too.")},
          ["query"]),
    _tool("emergency_contacts", "Emergency phone numbers for a country, with their source and the date they "
          "were checked.",
          {"country_code": _text("Two-letter country code: MY, NP or JP.")},
          ["country_code"]),
    _tool("daylight", "Sunset time and the hours of daylight left at a place.",
          {"lat": _number("Latitude in degrees."), "lon": _number("Longitude in degrees."),
           "date": _text("The date, e.g. 2026-10-24."), "now": _text("Local time now, e.g. 16:05.")},
          ["lat", "lon", "date", "now"]),
    _tool("heat_index", "How hot it feels from air temperature and humidity (US NWS formula), with a risk level.",
          {"temp_c": _number("Air temperature in degrees C."), "rh": _number("Relative humidity in percent.")},
          ["temp_c", "rh"]),
    _tool("wind_chill", "How cold it feels from air temperature and wind speed (US NWS formula).",
          {"temp_c": _number("Air temperature in degrees C."), "wind_kmh": _number("Wind speed in km/h.")},
          ["temp_c", "wind_kmh"]),
    _tool("water_plan", "Litres of water to carry for a walk, from a cited guideline.",
          {"hours": _number("Hours of walking."), "temp_c": _number("Expected air temperature in degrees C."),
           "exertion": _text("How hard the walking is.", enum=["low", "moderate", "high"]),
           "people": _count("Number of people.")},
          ["hours", "temp_c", "exertion", "people"]),
    _tool("casualty_report", "Fill in a rescue handover report (what happened, injuries, signs, treatment) and a "
          "short version that fits in an SMS.",
          {"time_of_incident": _text("When it happened, e.g. 14:05."),
           "mechanism": _text("What happened."),
           "injuries_or_illness": _text("The injuries or illness."),
           "conscious": _text("How responsive the person is; unknown if you weren't told.",
                              enum=["alert", "voice", "pain", "unresponsive", "unknown"]),
           "breathing": _text("Their breathing; unknown if you weren't told.",
                              enum=["normal", "difficult", "absent", "unknown"]),
           "treatment_given": {"type": "array", "items": {"type": "string"},
                               "description": "What has been done so far."},
           "location_description": _text("Where you are, as precisely as you can say."),
           "group_size": _count("How many people are in the group."),
           "needs": _text("What you need, e.g. a stretcher or a helicopter."),
           "lat": _number("Latitude in degrees, if known."),
           "lon": _number("Longitude in degrees, if known.")},
          ["time_of_incident", "mechanism", "injuries_or_illness", "conscious", "breathing", "treatment_given",
           "location_description", "group_size"]),
]


def tool_call(name: str, arguments: dict) -> dict:
    """One tool call in an assistant message."""
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def tool_result(value: Any) -> str:
    """A tool's reply as the model reads it."""
    return json.dumps(value, ensure_ascii=False)


def search_view(pieces: list[dict]) -> list[dict]:
    """Search results as search_manuals shows them: no scores, offsets or country."""
    return [{key: piece[key] for key in ("chunk_id", "title", "section", "text")} for piece in pieces]


def trip_line(profile: dict, names: dict[str, str] | None = None) -> str:
    """The one line that sums up the trip form (docs/INTERFACES.md, "Trip profile"), e.g.
    "Trip details: Nepal (NP), alpine trail at about 3,000 m, group of 4." The app and the
    training data both write it with this function, so the model sees one format. ``names``
    adds country names for codes beyond the ones emergency_contacts knows; "" if the form is empty.

    The place, date and time are for the daylight tool, whose arguments they are: ``lat`` and
    ``lon`` (written "lat 28.40 lon 83.80", both or neither), ``date`` ("2026-10-24") and ``time``
    (the local time, "16:05"), e.g. "..., group of 4, date 2026-10-24, local time 16:05."."""
    known = {**COUNTRIES, **(names or {})}
    parts = []
    code = profile.get("country")
    if code:
        parts.append(f"{known[code]} ({code})" if code in known else code)
    if profile.get("region"):
        parts.append(profile["region"])
    altitude = f"at about {profile['altitude_m']:,} m" if profile.get("altitude_m") else ""
    if profile.get("terrain"):
        parts.append(f"{profile['terrain']} {altitude}".strip())
    elif altitude:
        parts.append(altitude)
    if profile.get("lat") is not None and profile.get("lon") is not None:
        parts.append(f"lat {profile['lat']:.2f} lon {profile['lon']:.2f}")
    if profile.get("season"):
        parts.append(profile["season"])
    if profile.get("group_size"):
        parts.append("alone" if profile["group_size"] == 1 else f"group of {profile['group_size']}")
    if profile.get("date"):
        parts.append(f"date {profile['date']}")
    if profile.get("time"):
        parts.append(f"local time {profile['time']}")
    return f"{TRIP_PREFIX}{', '.join(parts)}." if parts else ""


def user_message(text: str, profile: dict | None = None, names: dict[str, str] | None = None) -> str:
    """What goes in the user turn: the trip-details line, a blank line, then what they typed."""
    line = trip_line(profile, names) if profile else ""
    return f"{line}\n\n{text}" if line else text


def decline() -> dict:
    """The whole answer to a request outside first aid, health and safety on a trip: NON_MEDICAL, the
    OUT_OF_SCOPE sentence as the only step and nothing else. The training data and the app give
    the same one, and the eval scorer counts it as a refusal."""
    return {"triage": "NON_MEDICAL", "steps": [OUT_OF_SCOPE], "warnings": [], "citations": [],
            "evacuate": {"recommended": False, "reason": "Not a first-aid or safety question."}, "casualty_report": None}


def answer_text(answer: dict) -> str:
    """The model's final reply: the answer as JSON, its keys in the order docs/INTERFACES.md gives."""
    ordered = {key: answer[key] for key in ANSWER_KEYS}
    ordered["evacuate"] = {"recommended": answer["evacuate"]["recommended"], "reason": answer["evacuate"]["reason"]}
    return json.dumps(ordered, ensure_ascii=False)


# B1's worked example: one finished conversation (a scald, so a red-flag call order: contacts first, then the
# search), shown before the question. The contacts are a literal copy of ota.tools.emergency.CONTACTS["MY"]
# (this file can't import the tools package, which imports it); a test compares them. The extract is the
# real piece ifrc2025_s247_c01 cut down, verbatim, to its heading, steps 1 to 6, the "During cooling" paragraph,
# the ice sentence, the blisters sentence and the shock paragraph.
FEW_SHOT = [
    {"role": "user", "content": user_message(
        "A pot of boiling water tipped over my friend's forearm at camp. The skin is red and blistering. "
        "What do we do?", {"country": "MY", "terrain": "rainforest trail", "group_size": 3})},
    {"role": "assistant", "content": "", "tool_calls": [
        tool_call("emergency_contacts", {"country_code": "MY"}),
        tool_call("search_manuals", {"query": "burn from boiling water first aid", "k": 3, "country": "MY"})]},
    {"role": "tool", "name": "emergency_contacts", "content": tool_result({
        "country_code": "MY", "country": "Malaysia",
        "numbers": [{"service": "police, ambulance and fire", "number": "999"}],
        "source": "https://www.gov.uk/foreign-travel-advice/malaysia/health", "checked": "2026-10-24"})},
    {"role": "tool", "name": "search_manuals", "content": tool_result([{
        "chunk_id": "ifrc2025_s247_c01",
        "title": "International First Aid, Resuscitation and Education Guidelines 2025",
        "section": "Burns: First aid steps",
        "text": (
            "First aid steps\n"
            "1. Cool the burn with clean running water for at least 10 minutes, ideally 20 minutes.\n"
            "2. Access EMS if the burn is large, deep or close to the face, mouth, throat or genital area, or\n"
            "if it is the result of chemical products, electricity or flames.\n"
            "3. As long as they are not stuck to the skin, remove any clothing and jewellery on or near the\n"
            "burned skin. It will be much harder to remove jewellery once the inflammatory process\n"
            "has set in.\n"
            "4. After cooling, cover the wound with a dressing that maintains moisture, contours easily to\n"
            "the wound and is non-stick (e.g.hydrogel).\n"
            "5. If necessary, cover the burn with a wet cloth or plastic cling wrap while transporting the\n"
            "person to medical care.\n"
            "6. Reassure the person and monitor their responsiveness, breathing and temperature,\n"
            "especially if it is a child or a vulnerable person (e.g. older adult, person with diabetes).\n\n"
            "During cooling, letting the water flow over the burn may be more comfortable for the person\n"
            "than aiming the water flow directly on top of the burn. Do not use ice-cold water, as this may\n"
            "lead to hypothermia, particularly in children or in the case of large burns.\n\n"
            "Do not apply ice, as this may aggravate the injury.\n\n"
            "If the burn has blisters, leave them intact and seek medical advice.\n\n"
            "If the burn is large, there is a risk that the person will develop Shock. To help a person with\n"
            "shock, it is necessary to assist them to lie down and keep them warm. If possible, prevent the\n"
            "burn from coming into contact with the ground to keep the burn clean.")}])},
    {"role": "assistant", "content": answer_text({
        "triage": "URGENT",
        "steps": ["Call 999 now if the burn is large, deep or on the face; otherwise get them to medical care today.",
                  "Cool the burn under clean running water for at least 10 minutes, ideally 20.",
                  "Take off clothing and jewellery near the burn unless they are stuck to the skin.",
                  "After cooling, cover it with a clean, moist, non-stick dressing, or clean cling wrap for the "
                  "walk out.",
                  "Keep them warm and watch their breathing and responsiveness on the way."],
        "warnings": ["Do NOT apply ice or ice-cold water.",
                     "Do NOT burst the blisters; leave them intact.",
                     "A large burn can bring on shock: if they feel faint, help them lie down and keep them warm."],
        "citations": ["ifrc2025_s247_c01"],
        "evacuate": {"recommended": True, "reason": "A scald with blisters needs medical advice today."},
        "casualty_report": None})},
]

# The prompt styles the eval runs: B0 is "plain", the trained prompt is "tuned", B1 is "tuned-fewshot".
STYLES = ("plain", "tuned", "tuned-fewshot")


def system_messages(style: str) -> list[dict]:
    """The messages that open a conversation in the given style. A fresh copy every call, because the
    agent loop appends to the list it gets."""
    if style == "plain":
        messages = [{"role": "system", "content": PLAIN_SYSTEM_PROMPT}]
    elif style == "tuned":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    elif style == "tuned-fewshot":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *FEW_SHOT]
    else:
        raise ValueError(f"unknown prompt style {style!r}; use one of: {', '.join(STYLES)}")
    return copy.deepcopy(messages)
