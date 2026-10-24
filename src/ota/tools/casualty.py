"""casualty_report: the rescue handover form and its SMS version (team plan T2, Nixon)."""

from __future__ import annotations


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
    """
    raise NotImplementedError("T2 (Nixon): casualty_report")
