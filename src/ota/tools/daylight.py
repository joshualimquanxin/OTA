"""daylight: sunset and the hours of light left at a place (team plan T2, Nixon)."""

from __future__ import annotations


def daylight(lat: float, lon: float, date: str, now: str) -> dict:
    """Sunset time and the hours of daylight left at a place.

    T2 (Nixon). Method: the sunset depends on the place's time zone, which latitude and
    longitude alone don't give; ``timezonefinder.TimezoneFinder().timezone_at(lat=lat, lng=lon)``
    works it out offline (e.g. "Asia/Kathmandu"), and ``zoneinfo.ZoneInfo(name)`` turns it into
    a tzinfo. Then ``astral.sun.sun(astral.Observer(lat, lon), date=<date>, tzinfo=<tz>)["sunset"]``
    is the sunset in local time. daylight_left_h is the hours from ``now`` (local time, "16:05")
    to sunset, 1 decimal, and 0 once the sun has set.
    Return {"sunset": "17:26", "daylight_left_h": 1.4}. Bad input (a date that isn't
    YYYY-MM-DD, a time that isn't HH:MM, a latitude or longitude out of range, or a place
    where the sun doesn't set that day) comes back as {"error": "..."}.
    Check: Kathmandu (27.7172, 85.3240) on 2026-10-24 has sunset at 17:26 (tests/test_tools.py).
    """
    raise NotImplementedError("T2 (Nixon): daylight")
