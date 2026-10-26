"""Common trekking places for the trip form's place picker, so the daylight tool gets a latitude and longitude.

The coordinates are approximate (to about 0.1°, a few kilometres), which moves sunset by under
a minute. They are not from a source in data/DATA_CARD.md: check each on a map (OpenStreetMap)
before the demo. A place not listed can be typed in as coordinates.
"""

from __future__ import annotations

PLACES = {
    "NP": {
        "Kathmandu": (27.72, 85.32),
        "Pokhara": (28.21, 83.99),
        "Ghorepani / Poon Hill": (28.40, 83.70),
        "Annapurna Base Camp": (28.53, 83.88),
        "Thorong La (Annapurna Circuit)": (28.79, 83.94),
        "Langtang (Kyanjin Gompa)": (28.21, 85.56),
        "Namche Bazaar": (27.80, 86.71),
        "Everest Base Camp": (28.00, 86.85),
    },
    "MY": {
        "Kinabalu Park": (6.01, 116.54),
        "Mount Kinabalu summit": (6.08, 116.56),
        "Gunung Mulu National Park": (4.04, 114.81),
        "Taman Negara (Kuala Tahan)": (4.38, 102.40),
        "Gunung Tahan": (4.63, 102.23),
        "Cameron Highlands": (4.47, 101.38),
        "Penang National Park": (5.46, 100.20),
    },
    "JP": {
        "Mount Fuji (Yoshida 5th station)": (35.39, 138.73),
        "Mount Fuji summit": (35.36, 138.73),
        "Mount Takao": (35.63, 139.24),
        "Kamikochi": (36.25, 137.64),
        "Kumano Kodo (Hongu)": (33.84, 135.77),
        "Yakushima (Jomon Sugi)": (30.36, 130.53),
        "Daisetsuzan (Asahidake)": (43.66, 142.85),
    },
}
OTHER = "Somewhere else (type the coordinates)"


def choices(country: str | None) -> list[str]:
    """The places to pick from for a country, then "somewhere else"; just "somewhere else" without a country."""
    return [*PLACES.get(country or "", {}), OTHER]
