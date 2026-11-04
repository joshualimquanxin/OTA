"""The trip profile the app sends with each message (docs/INTERFACES.md, "Trip profile")."""

from __future__ import annotations

import re
from datetime import datetime

FORM_KEYS = ("country", "region", "terrain", "altitude_m", "group_size", "lat", "lon", "time")
TIME = re.compile(r"([01]?\d|2[0-3])[:.]([0-5]\d)")


def typed_time(text: str | None) -> str | None:
    """A typed local time as "HH:MM" ("7:30" and "07.30" both give "07:30"); None if it isn't a time."""
    match = TIME.fullmatch((text or "").strip())
    return f"{int(match[1]):02d}:{match[2]}" if match else None


def from_form(values: dict) -> dict:
    """The trip profile from the trip form's fields: a field left empty is left out, so an empty
    form adds no "Trip details:" line. ``lat`` and ``lon`` go in together or not at all, as the
    daylight tool needs both. A typed ``time`` that isn't a time is left out, so the laptop's clock is used."""
    profile = {key: values[key] for key in FORM_KEYS
               if values.get(key) is not None and not (isinstance(values[key], str) and not values[key].strip())}
    if ("lat" in profile) != ("lon" in profile):
        profile.pop("lat", None)
        profile.pop("lon", None)
    if "time" in profile:
        profile["time"] = typed_time(profile["time"])
        if profile["time"] is None:
            del profile["time"]
    return profile


def with_clock(profile: dict, now: datetime | None = None) -> dict:
    """A copy of the trip profile with ``date`` ("2026-10-24") and ``time`` ("16:05") from the laptop's
    clock, so the model can call ``daylight`` without guessing. The clock is read each time a message
    is sent, not when the form is filled in. It is taken to show the local time of the trip: a laptop
    still set to another time zone gives the wrong daylight. A ``date`` or ``time`` already in the
    profile is kept, so a form that lets the person type them wins."""
    now = datetime.now() if now is None else now
    return {"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M"), **profile}
