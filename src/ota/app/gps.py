"""The GPS button's offline logic (owner: Safety & testing, task F9; project log rows 109, 162, 177).

To build: the app gets the phone's position from the browser (``navigator.geolocation``; Chrome allows
it on localhost, and GPS works in flight mode with Location on). These functions turn that position into
the trip form's fields, with no network call:

- ``country_for_point``: "MY", "NP" or "JP" for a point in one of our three countries, else None.
  ``timezonefinder`` (already in requirements.txt, offline) is one way: Asia/Kuala_Lumpur and
  Asia/Kuching are Malaysia, Asia/Kathmandu is Nepal, Asia/Tokyo is Japan.
- ``nearest_place``: the place picker's place (``ota.app.places.PLACES``) within ``max_km`` of the point,
  so the trip line names a place the model was trained on; None when none is that close.
- ``form_values``: what the button writes into the trip form (``country``, ``place``, and ``lat``/``lon``;
  ``places.OTHER`` with the exact coordinates when no picker place is close).

The safety point of the button: the right country's emergency numbers appear without the person setting
the country, and the coordinates go into the Emergency pop-up and the casualty report for the rescuers.
The trip-details line format itself doesn't change (docs/INTERFACES.md, "Trip profile").

Remove the ``NotImplementedError`` and the ``xfail`` markers in ``tests/test_gps.py`` when it works.
"""

from __future__ import annotations


def country_for_point(lat: float, lon: float) -> str | None:
    raise NotImplementedError("F9 (Darren): MY, NP or JP for a point, offline")


def nearest_place(lat: float, lon: float, max_km: float = 30.0) -> tuple[str, str] | None:
    """``(country_code, place)`` of the closest picker place within ``max_km``, else None."""
    raise NotImplementedError("F9 (Darren): the closest place in places.PLACES")


def form_values(lat: float, lon: float) -> dict:
    """The trip form's fields for this position: country, place, and lat/lon."""
    raise NotImplementedError("F9 (Darren): the trip form's fields from a GPS fix")
