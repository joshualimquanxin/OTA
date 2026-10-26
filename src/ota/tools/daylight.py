"""daylight: sunset and the hours of light left at a place (team plan T2, Nixon)."""

from __future__ import annotations

import re
from datetime import date as Date, datetime, time as Time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from astral import Observer
from astral.sun import sun


@lru_cache(maxsize=1)
def _finder():
    from timezonefinder import TimezoneFinder  # loading its data takes a moment, so only once

    return TimezoneFinder()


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

    The sunset is the sun's upper edge at the horizon on flat ground: in a valley or behind a
    ridge the light fades earlier, and it is only dusk for about half an hour after sunset.
    Before sunrise the answer is still the hours until sunset.
    """
    for name, value in (("lat", lat), ("lon", lon)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value != value:
            return {"error": f"{name} should be a number in degrees (like {27.7172 if name == 'lat' else 85.324})."}
    if not -90 <= lat <= 90:
        return {"error": f"lat should be between -90 and 90 degrees, not {lat}. Kathmandu is about 27.7."}
    if not -180 <= lon <= 180:
        return {"error": f"lon should be between -180 and 180 degrees, not {lon}. Kathmandu is about 85.3."}
    if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return {"error": f"date should be written YYYY-MM-DD (like 2026-10-24), not {date!r}."}
    try:
        day = Date.fromisoformat(date)
    except ValueError:
        return {"error": f"{date} is not a real date. Write it YYYY-MM-DD (like 2026-10-24)."}
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", now) if isinstance(now, str) else None
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        return {"error": f"now should be the local time written HH:MM (like 16:05), not {now!r}."}

    zone = _finder().timezone_at(lat=lat, lng=lon)
    if zone is None:
        return {"error": f"Could not work out a time zone for {lat}, {lon}. Check the latitude and longitude."}
    tz = ZoneInfo(zone)
    try:
        sunset = sun(Observer(lat, lon), date=day, tzinfo=tz)["sunset"]
    except ValueError:
        return {"error": f"The sun does not set at {lat}, {lon} on {date} (polar day or night), so there is no sunset."}

    current = datetime.combine(day, Time(int(match[1]), int(match[2])), tzinfo=tz)
    left = max(0.0, (sunset - current) / timedelta(hours=1))
    rounded = (sunset + timedelta(seconds=30)).replace(second=0, microsecond=0)  # nearest minute
    return {"sunset": rounded.strftime("%H:%M"), "daylight_left_h": round(left, 1)}
