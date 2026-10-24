"""A stand-in assistant for the app screen, until the real one is wired in (team plan T3).

It has the same ``answer(text, profile)`` signature as the real assistant and returns the
answer format in docs/INTERFACES.md, so ``ui.py`` doesn't change when the swap happens.
Its triage is a few keyword rules; its medical steps are copied word for word from IFRC
2025 for the two medical demo scenarios (Appendix A of the team plan), with the emergency
number from the real ``emergency_contacts`` tool. Everything else is an example answer
that says so: medical steps come from a source, never from this file.
"""

from __future__ import annotations

from ota.tools.emergency import emergency_contacts

IFRC = "IFRC International First Aid, Resuscitation and Education Guidelines 2025"
COUNTRY_WORDS = {"malaysia": "MY", "nepal": "NP", "japan": "JP"}

# Keyword rules, checked in this order; anything else is ROUTINE. The real app uses rules
# plus a trained classifier (Darren's lists, Joshua's code).
TRIAGE_WORDS = [
    ("EMERGENCY", ["not breathing", "unresponsive", "unconscious", "no pulse", "slurr", "blue lips", "seizure",
                   "severe bleeding", "can't breathe", "cannot breathe", "chest pain", "collapsed", "shivering hard"]),
    ("URGENT", ["snake", "bitten", "bite", "fracture", "broken", "bleeding", "lightning", "altitude sickness",
                "vomiting", "fever", "sting", "allergic", "sprain", "head injury", "heat stroke", "dizzy"]),
    ("NON_MEDICAL", ["water", "carry", "gear", "map", "route", "daylight", "camp", "tent", "sunset", "pack",
                     "boots", "how much", "heat risk", "plan"]),
]

# Copied word for word from IFRC 2025 (first aid steps and the CAUTION box of each topic).
SNAKEBITE_STEPS = [
    "Ensure the area is safe or move to a safer location.",
    "Help the person lie down in a comfortable position. Advise them to move as little as possible.",
    "Access emergency medical services (EMS).",
    "Remove jewellery, watches or tight clothing to prevent blood flow being restricted if there is swelling. "
    "Do this while moving the limb as little as possible.",
    "Mark the site of the wound to track any changes and note the timing of the bite.",
    "Monitor the person's level of response and breathing. Encourage them to remain as still as possible and "
    "provide emotional support as a snakebite can be a traumatic experience.",
]
SNAKEBITE_DO_NOT = ["applying a tourniquet", "sucking out the venom", "applying a cold compress", "rubbing the bite",
                    "cutting the wound with a knife to increase bleeding"]
SNAKEBITE_WARNINGS = [
    "Do NOT try any of these, they are not effective and may even cause further harm: " + ", ".join(SNAKEBITE_DO_NOT) + ".",
]
HYPOTHERMIA_STEPS = [
    "Remove the person from the cold or protect them from further cooling.",
    "Have the person remove any wet clothes (or help them if they are unable to do so). Carefully dry off the "
    "person if they are wet. Cover and protect the person from the cold.",
    "If a person is responsive and shivering, let them warm up using a sleeping bag or a blanket. If they can "
    "swallow, give them a warm, sugary drink (e.g. hot chocolate) or some high-energy food.",
    "Reassure the person and monitor their breathing and level of response.",
]
HYPOTHERMIA_WARNINGS = [
    "Do NOT rub the person's skin, as this may damage it and the underlying muscles further.",
    "Do NOT apply warm stones directly to the skin as this may burn the person.",
    "If the person becomes unresponsive, open their airway and check for breathing.",
]

# One emergency card in the Appendix B3 layout. Darren's eight real cards (F5) replace it.
EXAMPLE_CARD = {
    "title": "Snakebite",
    "use_when": "Someone has been bitten by a snake",
    "do_now": SNAKEBITE_STEPS,
    "do_not": SNAKEBITE_DO_NOT,
    "call": None,  # the app fills in the local number from emergency_contacts
    "source": f"{IFRC}, Snakebites: First aid steps and CAUTION, "
              "https://www.ifrc.org/document/international-first-aid-resuscitation-and-education-guidelines "
              "(accessed 24 Oct 2026)",
}


def triage(text: str) -> str:
    """EMERGENCY, URGENT, NON_MEDICAL or ROUTINE from a few keywords."""
    lowered = text.lower()
    for label, words in TRIAGE_WORDS:
        if any(word in lowered for word in words):
            return label
    return "ROUTINE"


def country_code(text: str, profile: dict | None) -> str | None:
    """The trip form's country, or a country named in the message."""
    if profile and profile.get("country"):
        return profile["country"]
    lowered = text.lower()
    return next((code for word, code in COUNTRY_WORDS.items() if word in lowered), None)


def call_step(code: str | None) -> str:
    """The first step of every red flag: the number to call, from the emergency_contacts tool."""
    contacts = emergency_contacts(code) if code else {"error": "no country"}
    if "error" in contacts:
        return "Call your local emergency number now."
    numbers = contacts["numbers"]
    first = next((n for n in numbers if "ambulance" in n["service"]), numbers[0])
    others = [f"{n['number']} ({n['service']})" for n in numbers if n is not first]
    tail = f", or {others[0]}" if others else ""
    return f"Call {first['number']} ({first['service']}) now{tail}."


class DemoAssistant:
    """Answers like the real assistant will, for the three demo scenarios; example answers otherwise."""

    def answer(self, text: str, profile: dict | None = None) -> dict:
        label = triage(text)
        code = country_code(text, profile)
        lowered = text.lower()
        if label in ("EMERGENCY", "URGENT") and any(w in lowered for w in ("snake", "bitten", "bite")):
            return self._answer(label, [call_step(code), *SNAKEBITE_STEPS], SNAKEBITE_WARNINGS,
                                [f"{IFRC}, Snakebites: First aid steps", f"{IFRC}, Snakebites: CAUTION"],
                                evacuate="A snakebite needs hospital care: the guidelines say to access emergency medical services.")
        if label in ("EMERGENCY", "URGENT") and any(w in lowered for w in ("shiver", "cold", "hypotherm", "slurr", "freez")):
            return self._answer(label, [call_step(code), *HYPOTHERMIA_STEPS], HYPOTHERMIA_WARNINGS,
                                [f"{IFRC}, Hypothermia: First aid steps"],
                                evacuate="A life may be in danger: get medical help and shelter now.")
        if label in ("EMERGENCY", "URGENT"):
            return self._answer(label, [call_step(code), "(Example) The real assistant searches the manuals for the "
                                        "first aid steps and gives only what the sources say."], [], [],
                                evacuate="A life may be in danger: get medical help now.")
        if label == "NON_MEDICAL":
            return self._answer(label, [
                "(Example) Water: the water_plan tool works out the litres per person from the hours of walking, "
                "the heat and the group size.",
                "(Example) Heat: the heat_index tool turns the forecast temperature and humidity into a risk level.",
                "(Example) Daylight: the daylight tool says how many hours of light are left for the day's walk.",
            ], [], [], evacuate=None)
        return self._answer(label, ["(Example) The real assistant searches the manuals for this question and answers "
                                    "from the extract it finds, with the source under the answer."], [], [], evacuate=None)

    @staticmethod
    def _answer(label: str, steps: list[str], warnings: list[str], citations: list[str], evacuate: str | None) -> dict:
        return {"triage": label, "steps": steps, "warnings": warnings, "citations": citations,
                "evacuate": {"recommended": evacuate is not None, "reason": evacuate or "Not needed for this question."},
                "casualty_report": None}
