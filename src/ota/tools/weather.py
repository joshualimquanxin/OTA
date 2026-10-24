"""heat_index and wind_chill: the US National Weather Service formulas (team plan T2, Nixon).

Both formulas are published in °F and mph, so convert on the way in and out:
°F = °C × 9/5 + 32; mph = km/h / 1.609344. Round results to 1 decimal.
"""

from __future__ import annotations


def heat_index(temp_c: float, rh: float) -> dict:
    """How hot it feels from air temperature and humidity (US NWS formula), with a risk level.

    T2 (Nixon). Method: the NWS heat index equation
    (https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml): the simple formula
    0.5 × (T + 61 + (T − 68) × 1.2 + RH × 0.094), and when its average with T is 80 °F or
    more, the full Rothfusz regression with its two adjustments (RH below 13% with T 80–112,
    and RH above 85% with T 80–87). Risk bands from the NWS chart, in °F: caution 80–90,
    extreme caution 90–103, danger 103–124, extreme danger 125 and above; below 80, "none".
    Return {"heat_index_c": 48.1, "risk": "danger", "source": "US NWS"}.
    Check: 33 °C and 80% humidity give 118.7 °F = 48.1 °C, "danger" (tests/test_tools.py).
    """
    raise NotImplementedError("T2 (Nixon): heat_index")


def wind_chill(temp_c: float, wind_kmh: float) -> dict:
    """How cold it feels from air temperature and wind speed (US NWS formula).

    T2 (Nixon). Method: the NWS wind chill equation (https://www.weather.gov/safety/cold-wind-chill-chart):
    35.74 + 0.6215 T − 35.75 V^0.16 + 0.4275 T V^0.16, with T in °F and V in mph. It only
    holds for T at or below 50 °F (10 °C) and V at or above 3 mph (4.8 km/h); outside that,
    return {"error": "..."} saying which limit was crossed and what the formula covers.
    Return {"wind_chill_c": -13.0, "source": "US NWS"}.
    Check: −5 °C with a 30 km/h wind gives 8.6 °F = −13.0 °C (tests/test_tools.py).
    """
    raise NotImplementedError("T2 (Nixon): wind_chill")
