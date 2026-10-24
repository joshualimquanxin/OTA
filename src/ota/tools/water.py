"""water_plan: how much water to carry (team plan T2, Nixon)."""

from __future__ import annotations


def water_plan(hours: float, temp_c: float, exertion: str, people: int) -> dict:
    """Litres of water to carry for a walk, from a cited guideline.

    T2 (Nixon). Method: take the rule from a source in data/DATA_CARD.md and name it in
    "source" (section included): the army manual's water chapter (ATP 3-50.21, chapter 3,
    "Hydration considerations", which gives intake by temperature and activity) or the CDC
    Yellow Book chapter on heat illness. Scale it by the hours of walking and the exertion
    level (low, moderate or high; checked before the call), round up to the nearest 0.5 L,
    and multiply by the number of people.
    Return {"litres_per_person": 3.0, "litres_total": 12.0, "source": "..."}.
    """
    raise NotImplementedError("T2 (Nixon): water_plan")
