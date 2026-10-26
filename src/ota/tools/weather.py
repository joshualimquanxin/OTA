"""heat_index and wind_chill: the US National Weather Service formulas (team plan T2, Nixon).

Both formulas are published in °F and mph, so convert on the way in and out:
°F = °C × 9/5 + 32; mph = km/h / 1.609344. Round results to 1 decimal.
"""

from __future__ import annotations

import math


def _f(temp_c: float) -> float:
    return temp_c * 9 / 5 + 32


def _c(temp_f: float) -> float:
    return (temp_f - 32) * 5 / 9


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# NWS heat index chart, in °F: the lowest heat index of each band. Below 80 °F: "none".
# 124 to 125 °F falls between "danger" (103-124) and "extreme danger" (125+) on the chart; we call it danger.
_HEAT_BANDS = ((125, "extreme danger"), (103, "danger"), (90, "extreme caution"), (80, "caution"))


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

    The NWS chart assumes shade and light wind; full sun can add up to 15 °F. Below 80 °F
    the heat index is the simple formula's value and the risk is "none".
    """
    if not _number(temp_c) or not _number(rh):
        return {"error": "heat_index needs temp_c in degrees C (like 33) and rh in percent (like 80)."}
    if not 0 <= rh <= 100:
        return {"error": f"rh is relative humidity in percent, between 0 and 100, not {rh}. Try rh=80."}
    if not -60 <= temp_c <= 60:
        return {"error": f"temp_c should be an air temperature in degrees C between -60 and 60, not {temp_c}."}

    t, r = _f(temp_c), float(rh)
    index = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094)
    if (index + t) / 2 >= 80:
        index = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 0.00683783 * t * t
                 - 0.05481717 * r * r + 0.00122874 * t * t * r + 0.00085282 * t * r * r - 0.00000199 * t * t * r * r)
        if r < 13 and 80 <= t <= 112:
            index -= ((13 - r) / 4) * math.sqrt((17 - abs(t - 95.0)) / 17)
        elif r > 85 and 80 <= t <= 87:
            index += ((r - 85) / 10) * ((87 - t) / 5)
    risk = next((name for floor, name in _HEAT_BANDS if index >= floor), "none")
    return {"heat_index_c": round(_c(index), 1), "risk": risk, "source": "US NWS"}


def wind_chill(temp_c: float, wind_kmh: float) -> dict:
    """How cold it feels from air temperature and wind speed (US NWS formula).

    T2 (Nixon). Method: the NWS wind chill equation (https://www.weather.gov/safety/cold-wind-chill-chart):
    35.74 + 0.6215 T − 35.75 V^0.16 + 0.4275 T V^0.16, with T in °F and V in mph. It only
    holds for T at or below 50 °F (10 °C) and V at or above 3 mph (4.8 km/h); outside that,
    return {"error": "..."} saying which limit was crossed and what the formula covers.
    Return {"wind_chill_c": -13.0, "source": "US NWS"}.
    Check: −5 °C with a 30 km/h wind gives 8.6 °F = −13.0 °C (tests/test_tools.py).
    """
    if not _number(temp_c) or not _number(wind_kmh):
        return {"error": "wind_chill needs temp_c in degrees C (like -5) and wind_kmh in km/h (like 30)."}
    if temp_c > 10:
        return {"error": f"The wind chill formula only covers air temperatures of 10 °C or lower, not {temp_c} °C. "
                         "At warmer temperatures wind chill does not apply."}
    if wind_kmh < 4.8:
        return {"error": f"The wind chill formula only covers wind of 4.8 km/h or more, not {wind_kmh} km/h. "
                         "In lighter wind, use the air temperature."}

    t, v = _f(temp_c), wind_kmh / 1.609344
    chill = 35.74 + 0.6215 * t - 35.75 * v ** 0.16 + 0.4275 * t * v ** 0.16
    return {"wind_chill_c": round(_c(chill), 1), "source": "US NWS"}
