"""water_plan: how much water to carry (team plan T2, Nixon)."""

from __future__ import annotations

import math

# Litres a person drinks per hour of walking, by exertion.
#
# Hot weather (at or above HOT_FROM_C): CDC/NIOSH "Heat Stress: Hydration" (2017,
# https://stacks.cdc.gov/view/cdc/45851): "When working in the heat, drink 1 cup (8 ounces) of water
# every 15-20 minutes. This translates to 3/4-1 quart (24-32 ounces) per hour. Do not drink more than
# 48 oz (1 1/2 quarts) per hour!" 3/4 quart = 0.71 L and 1 quart = 0.95 L; "low" takes the bottom of that
# range, "high" the top and "moderate" the middle. The cap (1.4 L an hour) is never reached.
#
# Cooler weather: HALF the hot rate. This is the team's assumption, not a published figure: none of our
# sources gives litres per hour by temperature and activity. Change it if a source turns up.
HOT_FROM_C = 27  # 80 °F, where the NWS heat index starts to count (the same line heat_index uses)
HOT_L_PER_H = {"low": 0.71, "moderate": 0.83, "high": 0.95}
COOL_FACTOR = 0.5

SOURCE_HOT = ("CDC/NIOSH, Heat Stress: Hydration (2017): 3/4 to 1 quart (0.7 to 0.95 L) an hour when working in heat; "
              "the exertion level picks where in that range")
SOURCE_COOL = ("Half the CDC/NIOSH rate for working in heat (Heat Stress: Hydration, 2017): a team assumption, "
               "as no source gives a rate for cooler weather. US Army ATP 3-50.21, 3-3: 2 to 3 quarts a day "
               "even with little activity at 68 °F")


def water_plan(hours: float, temp_c: float, exertion: str, people: int) -> dict:
    """Litres of water to carry for a walk, from a cited guideline.

    T2 (Nixon). Method: litres an hour (HOT_L_PER_H, by exertion: low, moderate or high) times the
    hours of walking, halved below HOT_FROM_C, rounded up to the nearest 0.5 L, times the number of
    people; "source" names the rule used.
    Return {"litres_per_person": 3.0, "litres_total": 12.0, "source": "..."}.

    Where the rule comes from (checked 26 Oct 2026). The stub said to use ATP 3-50.21 chapter 3 or
    the CDC Yellow Book heat chapter, but neither gives an intake rule: ATP 3-50.21 has only
    2 to 3 quarts a day at 68 °F with little activity (3-3) and sweat losses up to 3.5 quarts an
    hour in the heat (3-4), and the Yellow Book gives no litres. The one quotable rule is the
    CDC/NIOSH fact sheet above, so the tool is built on that. It says how much to drink, not whether
    water can be refilled on the way: the answer is what to carry if it can't.
    """
    if not isinstance(hours, (int, float)) or isinstance(hours, bool) or not math.isfinite(hours) or hours <= 0:
        return {"error": f"hours should be the hours of walking, more than 0 (like 6), not {hours!r}."}
    if hours > 72:
        return {"error": f"hours is {hours}: this plans one walk, up to 72 hours. Plan a longer trip a day at a time."}
    if not isinstance(temp_c, (int, float)) or isinstance(temp_c, bool) or not -60 <= temp_c <= 60:
        return {"error": f"temp_c should be the expected air temperature in degrees C (like 30), not {temp_c!r}."}
    if exertion not in HOT_L_PER_H:
        return {"error": f"exertion should be one of {', '.join(HOT_L_PER_H)}, not {exertion!r}."}
    if not isinstance(people, int) or isinstance(people, bool) or people < 1:
        return {"error": f"people should be a whole number of 1 or more (like 4), not {people!r}."}

    hot = temp_c >= HOT_FROM_C
    rate = HOT_L_PER_H[exertion] * (1 if hot else COOL_FACTOR)
    per_person = math.ceil(round(rate * hours, 6) * 2) / 2  # up to the nearest 0.5 L
    return {"litres_per_person": per_person, "litres_total": per_person * people,
            "source": SOURCE_HOT if hot else SOURCE_COOL}
