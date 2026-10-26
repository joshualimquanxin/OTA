"""The trip profile the app sends with each message (docs/INTERFACES.md, "Trip profile")."""

from __future__ import annotations

from datetime import datetime


def with_clock(profile: dict, now: datetime | None = None) -> dict:
    """A copy of the trip profile with ``date`` ("2026-10-24") and ``time`` ("16:05") from the laptop's
    clock, so the model can call ``daylight`` without guessing. The clock is read each time a message
    is sent, not when the form is filled in. It is taken to show the local time of the trip: a laptop
    still set to another time zone gives the wrong daylight. A ``date`` or ``time`` already in the
    profile is kept, so a form that lets the person type them wins."""
    now = datetime.now() if now is None else now
    return {"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M"), **profile}
