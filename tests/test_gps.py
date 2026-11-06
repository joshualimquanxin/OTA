"""F9 (Safety & testing): the GPS button's offline logic (project log row 177).

These tests define "done" for ``ota.app.gps``. They fail with NotImplementedError until it is built
(``xfail(strict=True)``); when they pass, delete the markers. The button itself (reading the browser's
position in ``ui.py``) is checked by hand on the laptop and on the phone, as the handover says.
"""

from __future__ import annotations

import pytest

from ota.app import gps, places

TODO = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="F9: ota.app.gps not built yet")


@TODO
@pytest.mark.parametrize("lat,lon,code", [
    (27.7172, 85.3240, "NP"),    # Kathmandu
    (28.0026, 86.8528, "NP"),    # Everest Base Camp, Nepal side
    (3.1390, 101.6869, "MY"),    # Kuala Lumpur
    (5.9804, 116.0735, "MY"),    # Kota Kinabalu, Sabah (Malaysian Borneo)
    (1.5535, 110.3593, "MY"),    # Kuching, Sarawak
    (35.6762, 139.6503, "JP"),   # Tokyo
    (35.3606, 138.7274, "JP"),   # Mount Fuji
    (1.3521, 103.8198, None),    # Singapore
    (29.6520, 91.1721, None),    # Lhasa, China
    (13.7563, 100.5018, None),   # Bangkok
])
def test_country_for_point(lat, lon, code):
    assert gps.country_for_point(lat, lon) == code


@TODO
@pytest.mark.parametrize("code,place", [(c, p) for c, named in places.PLACES.items() for p in named])
def test_a_picker_place_is_found_from_its_own_coordinates(code, place):
    lat, lon = places.PLACES[code][place]
    assert gps.nearest_place(lat, lon) == (code, place)


@TODO
def test_no_picker_place_far_from_every_one():
    assert gps.nearest_place(27.0, 87.9) is None          # eastern Nepal, far from every picker place
    assert gps.nearest_place(0.0, 160.0) is None          # the Pacific


@TODO
def test_form_values_near_a_place_pick_it():
    lat, lon = places.PLACES["NP"]["Namche Bazaar"]
    values = gps.form_values(lat + 0.01, lon - 0.01)
    assert values["country"] == "NP" and values["place"] == "Namche Bazaar"
    assert values["lat"] == pytest.approx(lat + 0.01) and values["lon"] == pytest.approx(lon - 0.01)


@TODO
def test_form_values_elsewhere_keep_the_coordinates():
    values = gps.form_values(27.0, 87.9)
    assert values["country"] == "NP" and values["place"] == places.OTHER
    assert (values["lat"], values["lon"]) == (27.0, 87.9)


@TODO
def test_form_values_outside_our_countries_set_no_country():
    values = gps.form_values(1.3521, 103.8198)
    assert values["country"] is None and (values["lat"], values["lon"]) == (1.3521, 103.8198)
