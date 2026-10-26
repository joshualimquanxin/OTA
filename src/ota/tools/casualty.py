"""casualty_report: the rescue handover form and its SMS version (team plan T2, Nixon)."""

from __future__ import annotations

SMS_LIMIT = 160
# "unknown" is accepted as well as the values in the tool table, so a model that wasn't told whether
# the person is breathing can say so instead of guessing.
CONSCIOUS = {"alert": "alert", "voice": "responds to voice", "pain": "responds to pain only",
             "unresponsive": "unresponsive", "unknown": "responsiveness unknown"}
BREATHING = {"normal": "breathing normal", "difficult": "breathing difficult", "absent": "NOT breathing",
             "unknown": "breathing unknown"}


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: max(limit - 1, 0)].rstrip() + "…"


def casualty_report(time_of_incident: str, mechanism: str, injuries_or_illness: str, conscious: str, breathing: str,
                    treatment_given: list[str], location_description: str, group_size: int, needs: str | None = None,
                    lat: float | None = None, lon: float | None = None) -> dict:
    """Fill in a rescue handover report (what happened, injuries, signs, treatment) and a short version that fits in an SMS.

    T2 (Nixon). Method: "report" is the casualty report in docs/INTERFACES.md ("Casualty
    report"): the fields as given, with signs = {"conscious": ..., "breathing": ..., "notes": ""}
    and location = {"description": ..., "lat": ..., "lon": ...}. "text" is one line of at most
    160 characters in the order a rescuer wants it: time, what happened, injuries, conscious
    and breathing, group size, location, needs; shorten the location and mechanism first
    when it runs long.
    Return {"report": {...}, "text": "14:05 fall 3 m onto rocks; suspected broken lower leg; ..."}.

    GPS, when given, is kept whole in the text: the location description is shortened instead.
    """
    if conscious not in CONSCIOUS:
        return {"error": f"conscious should be one of {', '.join(CONSCIOUS)}, not {conscious!r}."}
    if breathing not in BREATHING:
        return {"error": f"breathing should be one of {', '.join(BREATHING)}, not {breathing!r}."}
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 1:
        return {"error": f"group_size should be a whole number of 1 or more (like 4), not {group_size!r}."}
    if not isinstance(treatment_given, list) or not all(isinstance(item, str) for item in treatment_given):
        return {"error": 'treatment_given should be a list of short texts, like ["splinted the leg"]; use [] for nothing yet.'}
    for name, value in (("lat", lat), ("lon", lon)):
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            return {"error": f"{name} should be a number in degrees, or left out."}
    if (lat is None) != (lon is None):
        return {"error": "Give both lat and lon, or neither."}
    if lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return {"error": f"lat should be between -90 and 90 and lon between -180 and 180, not {lat}, {lon}."}
    needs = needs or ""

    report = {
        "time_of_incident": time_of_incident,
        "mechanism": mechanism,
        "injuries_or_illness": injuries_or_illness,
        "signs": {"conscious": conscious, "breathing": breathing, "notes": ""},
        "treatment_given": list(treatment_given),
        "location": {"description": location_description, "lat": lat, "lon": lon},
        "group_size": group_size,
        "needs": needs,
    }
    return {"report": report, "text": _sms(report)}


def _sms(report: dict) -> str:
    """One line of at most SMS_LIMIT characters: time, what happened, injuries, signs, group, location, needs."""
    place = report["location"]
    gps = f"GPS {place['lat']:.5f},{place['lon']:.5f}" if place["lat"] is not None else ""
    parts = {
        "time": str(report["time_of_incident"]).strip(),
        "mechanism": report["mechanism"],
        "injuries": report["injuries_or_illness"],
        "signs": f"{CONSCIOUS[report['signs']['conscious']]}, {BREATHING[report['signs']['breathing']]}",
        "group": f"group of {report['group_size']}",
        "place": place["description"],
        "gps": gps,
        "needs": f"needs {report['needs']}" if report["needs"] else "",
    }

    def build(limits: dict[str, int]) -> str:
        pieces = [parts["time"] + " " + _short(parts["mechanism"], limits["mechanism"])]
        pieces += [_short(parts["injuries"], limits["injuries"]), parts["signs"], parts["group"]]
        pieces += [_short(parts["place"], limits["place"]), parts["gps"], _short(parts["needs"], limits["needs"])]
        return "; ".join(piece for piece in pieces if piece.strip())

    limits = {"mechanism": 10_000, "injuries": 10_000, "place": 10_000, "needs": 10_000}
    # Shorten in this order, one at a time, until it fits: the location, the mechanism, the injuries, the needs.
    for key, floor in (("place", 12), ("mechanism", 12), ("injuries", 20), ("needs", 12)):
        text = build(limits)
        if len(text) <= SMS_LIMIT:
            return text
        excess = len(text) - SMS_LIMIT
        limits[key] = max(floor, min(limits[key], len(parts[key])) - excess)
    text = build(limits)
    return text if len(text) <= SMS_LIMIT else text[: SMS_LIMIT - 1].rstrip() + "…"
