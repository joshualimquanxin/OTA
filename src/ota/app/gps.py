"""The GPS button's offline logic (owner: Safety & testing, task F9; project log rows 109, 162, 177).

Built by Darren and in the app since 11 Nov (row 182). The app gets the phone's position from the browser
(``navigator.geolocation``; Chrome allows it on localhost, and GPS works in flight mode with Location on).
These functions turn that position into the trip form's fields, with no network call:

- ``country_for_point``: "MY", "NP" or "JP" for a point in one of our three countries, else None.
  It reads the point's time zone with ``timezonefinder`` (offline): Asia/Kuala_Lumpur and
  Asia/Kuching are Malaysia, Asia/Kathmandu is Nepal, Asia/Tokyo is Japan.
- ``nearest_place``: the place picker's place (``ota.app.places.PLACES``) within ``max_km`` of the point,
  so the trip line names a place the model was trained on; None when none is that close.
- ``form_values``: what the button writes into the trip form (``country``, ``place``, and ``lat``/``lon``;
  ``places.OTHER`` with the exact coordinates when no picker place is close).

The safety point of the button: the right country's emergency numbers appear without the person setting
the country, and the coordinates go into the Emergency pop-up and the casualty report for the rescuers.
The trip-details line format itself doesn't change (docs/INTERFACES.md, "Trip profile").
"""

from __future__ import annotations

import math
from timezonefinder import TimezoneFinder

from ota.app import places

_TF: TimezoneFinder | None = None

_TIMEZONE_TO_COUNTRY: dict[str, str] = {
    "Asia/Kathmandu": "NP",
    "Asia/Kuala_Lumpur": "MY",
    "Asia/Kuching": "MY",
    "Asia/Tokyo": "JP",
}


def _get_tf() -> TimezoneFinder:
    global _TF
    if _TF is None:
        _TF = TimezoneFinder()
    return _TF


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometres."""
    r = 6371.0  # Earth mean radius in km
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def country_for_point(lat: float, lon: float) -> str | None:
    """Return 'NP', 'MY', 'JP' if within one of our supported countries, else None."""
    tf = _get_tf()
    tz = tf.timezone_at(lat=lat, lng=lon)
    return _TIMEZONE_TO_COUNTRY.get(tz)


def nearest_place(lat: float, lon: float, max_km: float = 30.0) -> tuple[str, str] | None:
    """``(country_code, place)`` of the closest picker place within ``max_km``, else None."""
    best: tuple[str, str] | None = None
    best_dist = float("inf")

    for country, place_dict in places.PLACES.items():
        for place_name, (plat, plon) in place_dict.items():
            dist = _haversine_km(lat, lon, plat, plon)
            if dist < best_dist:
                best_dist = dist
                best = (country, place_name)

    if best is not None and best_dist <= max_km:
        return best
    return None


def form_values(lat: float, lon: float) -> dict:
    """The trip form's fields for this position: country, place, and lat/lon."""
    country = country_for_point(lat, lon)
    match = nearest_place(lat, lon)

    if match is not None:
        matched_country, matched_place = match
        return {
            "country": matched_country,
            "place": matched_place,
            "lat": lat,
            "lon": lon,
        }

    return {
        "country": country,
        "place": places.OTHER if country else None,
        "lat": lat,
        "lon": lon,
    }
