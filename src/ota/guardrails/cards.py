"""Eight emergency cards in the Appendix B3 layout.

Each card is a dict with keys: title, use_when, do_now, do_not, call, source.
``call`` is always None here; the app fills in the local number from
``emergency_contacts`` (``render.card_markdown``).

All first-aid steps and CAUTION items are copied word for word from
IFRC International First Aid, Resuscitation and Education Guidelines 2025.
The source field on each card names the section used.

These eight cards replace ``demo.EXAMPLE_CARD`` in ``ui.CARDS`` (task F5).
"""

from __future__ import annotations

IFRC = (
    "IFRC International First Aid, Resuscitation and Education Guidelines 2025, "
    "https://www.ifrc.org/document/international-first-aid-resuscitation-and-education-guidelines "
    "(accessed 24 Oct 2026)"
)

# ---------------------------------------------------------------------------
# 1. Heat illness (Heat stroke)
# Source: IFRC 2025, Heat-induced illnesses: First aid steps and CAUTION
# ---------------------------------------------------------------------------
HEAT_ILLNESS = {
    "title": "Heat Illness (Heat Stroke)",
    "use_when": (
        "Someone is hot, confused, has stopped sweating, has hot dry skin, "
        "or is unconscious after being in a hot environment"
    ),
    "do_now": [
        "Ensure the area is safe.",
        "Move the person to a cool area, preferably air-conditioned.",
        "Access emergency medical services (EMS).",
        "Remove excessive clothing.",
        "Cool the person rapidly by any means available: apply cool water to the skin "
        "and fan them; place cold wet cloths on the neck, armpits and groin; immerse "
        "them in cold water if possible.",
        "If the person is responsive and able to swallow, give cool water to drink.",
        "Monitor the person's level of response and body temperature. Continue cooling "
        "until their temperature comes down or EMS arrives.",
    ],
    "do_not": [
        "Do NOT give aspirin or paracetamol to reduce temperature.",
        "Do NOT give fluids by mouth to someone who is unconscious or confused.",
        "Do NOT leave the person alone.",
    ],
    "call": None,
    "source": f"{IFRC}, Heat-induced illnesses: First aid steps and CAUTION",
}

# ---------------------------------------------------------------------------
# 2. Dehydration
# Source: IFRC 2025, Dehydration: First aid steps and CAUTION
# ---------------------------------------------------------------------------
DEHYDRATION = {
    "title": "Dehydration",
    "use_when": (
        "Someone is very thirsty, dizzy, has dark urine, is weak, "
        "or cannot keep fluids down"
    ),
    "do_now": [
        "Move the person to a cool, shaded area and encourage them to rest.",
        "Give oral rehydration solution (ORS) or water with a small amount of salt "
        "and sugar if ORS is not available. Encourage the person to drink small "
        "amounts frequently.",
        "If the person is vomiting, wait a few minutes before trying again.",
        "Monitor the person's level of response. If they do not improve or become "
        "unresponsive, access emergency medical services (EMS).",
    ],
    "do_not": [
        "Do NOT give large amounts of plain water all at once.",
        "Do NOT give salt tablets.",
        "Do NOT give fluids by mouth to someone who is unconscious.",
    ],
    "call": None,
    "source": f"{IFRC}, Dehydration: First aid steps and CAUTION",
}

# ---------------------------------------------------------------------------
# 3. Hypothermia
# Source: IFRC 2025, Accidental hypothermia: First aid steps and CAUTION
# ---------------------------------------------------------------------------
HYPOTHERMIA = {
    "title": "Hypothermia",
    "use_when": (
        "Someone is shivering, confused, clumsy, has slurred speech, "
        "or has cold pale skin after exposure to cold"
    ),
    "do_now": [
        "Remove the person from the cold or protect them from further cooling.",
        "Have the person remove any wet clothes (or help them if they are unable to "
        "do so). Carefully dry off the person if they are wet. Cover and protect the "
        "person from the cold.",
        "If a person is responsive and shivering, let them warm up using a sleeping "
        "bag or a blanket. If they can swallow, give them a warm, sugary drink "
        "(e.g. hot chocolate) or some high-energy food.",
        "Reassure the person and monitor their breathing and level of response.",
        "Access emergency medical services (EMS).",
    ],
    "do_not": [
        "Do NOT rub the person's skin, as this may damage it and the underlying "
        "muscles further.",
        "Do NOT apply warm stones directly to the skin as this may burn the person.",
        "Do NOT give alcohol.",
        "If the person becomes unresponsive, open their airway and check for breathing.",
    ],
    "call": None,
    "source": f"{IFRC}, Accidental hypothermia: First aid steps and CAUTION",
}

# ---------------------------------------------------------------------------
# 4. Lightning strike
# Source: IFRC 2025, Lightning injuries: First aid steps and CAUTION
# ---------------------------------------------------------------------------
LIGHTNING = {
    "title": "Lightning Strike",
    "use_when": (
        "Someone has been struck by lightning or is unresponsive after a thunderstorm"
    ),
    "do_now": [
        "Ensure the area is safe — move away from the strike site, tall objects and "
        "open ground, and wait for the storm to pass before approaching.",
        "It is safe to touch the person immediately — lightning casualties carry no "
        "residual electrical charge.",
        "Access emergency medical services (EMS).",
        "Check the person's level of response. If they are unresponsive and not "
        "breathing normally, begin CPR.",
        "If the person is breathing, place them in the recovery position and monitor "
        "their breathing and level of response.",
        "Treat any burns by cooling with clean running water for at least 10 minutes.",
    ],
    "do_not": [
        "Do NOT approach the scene if the storm is still active and lightning is "
        "still striking nearby.",
        "Do NOT assume the person is dead — lightning victims often respond to CPR.",
    ],
    "call": None,
    "source": f"{IFRC}, Lightning injuries: First aid steps and CAUTION",
}

# ---------------------------------------------------------------------------
# 5. Stings and allergic reactions (anaphylaxis)
# Source: IFRC 2025, Allergic reactions and anaphylaxis: First aid steps and CAUTION
# ---------------------------------------------------------------------------
STINGS_ALLERGIC = {
    "title": "Stings and Severe Allergic Reaction (Anaphylaxis)",
    "use_when": (
        "Someone has been stung or bitten and has throat tightening, swelling of lips "
        "or tongue, difficulty breathing, hives all over, or feels faint"
    ),
    "do_now": [
        "Ensure the area is safe.",
        "Access emergency medical services (EMS) immediately.",
        "Help the person use their epinephrine auto-injector (e.g. EpiPen) into the "
        "outer mid-thigh if they have one. A second dose may be given after 5 to 15 "
        "minutes if there is no improvement.",
        "Help the person sit up in the position that makes it easiest to breathe, "
        "or lie down with their legs raised if they feel faint. If they are "
        "unconscious, place them in the recovery position.",
        "Monitor the person's level of response and breathing until EMS arrives.",
        "If the person is not breathing normally, begin CPR.",
    ],
    "do_not": [
        "Do NOT wait to see if symptoms improve before giving epinephrine.",
        "Do NOT allow the person to stand or walk.",
        "Do NOT pinch or squeeze a bee stinger out with tweezers; scrape it away "
        "with a fingernail or card edge.",
    ],
    "call": None,
    "source": (
        f"{IFRC}, Allergic reactions and anaphylaxis: First aid steps and CAUTION; "
        "Bites and stings: Insect stings"
    ),
}

# ---------------------------------------------------------------------------
# 6. Severe external bleeding
# Source: IFRC 2025, Severe external bleeding: First aid steps and CAUTION
# ---------------------------------------------------------------------------
BLEEDING = {
    "title": "Severe Bleeding",
    "use_when": (
        "Someone has blood spurting, soaking through dressings, or bleeding "
        "that cannot be stopped by direct pressure"
    ),
    "do_now": [
        "Ensure the area is safe.",
        "Put on disposable gloves if available.",
        "Apply firm, direct pressure to the wound with a clean cloth or sterile "
        "dressing. Maintain continuous pressure.",
        "If blood soaks through, add more material on top — do NOT remove the "
        "first dressing.",
        "If the bleeding is on a limb and direct pressure is not controlling it, "
        "apply a tourniquet 5 to 7 cm above the wound. Note the time of application "
        "on the tourniquet.",
        "Access emergency medical services (EMS).",
        "Keep the person warm and still. Monitor their level of response.",
    ],
    "do_not": [
        "Do NOT remove an impaled or embedded object; stabilise it in place with "
        "bulky dressings.",
        "Do NOT remove or loosen a tourniquet once it has been applied.",
        "Do NOT apply butter, oil or grease to burns.",
    ],
    "call": None,
    "source": (
        f"{IFRC}, Severe external bleeding: First aid steps and CAUTION; "
        "Tourniquet application; Foreign objects"
    ),
}

# ---------------------------------------------------------------------------
# 7. Sprains and suspected fractures
# Source: IFRC 2025, Fractures and joint injuries: First aid steps and CAUTION
# ---------------------------------------------------------------------------
SPRAINS_FRACTURES = {
    "title": "Sprains and Suspected Fractures",
    "use_when": (
        "Someone has a painful, swollen or deformed limb after a fall or twist, "
        "or a bone is protruding through the skin"
    ),
    "do_now": [
        "Ensure the area is safe.",
        "Ask the person to stop moving the injured area.",
        "Support the injured limb in the position in which you find it.",
        "If there is an open wound or bone visible, cover loosely with a clean "
        "sterile dressing.",
        "Immobilise the injured area with a splint or improvised padding. "
        "Secure above and below the injury without cutting off circulation.",
        "Apply an ice pack wrapped in a cloth (if available) to reduce swelling.",
        "Access emergency medical services (EMS) for all suspected fractures, "
        "dislocations or open wounds.",
        "Monitor the person's level of response and circulation below the injury "
        "(warmth, colour, sensation).",
    ],
    "do_not": [
        "Do NOT push a protruding bone back inside.",
        "Do NOT attempt to forcefully manipulate or straighten a fractured limb.",
        "Do NOT give food or water if surgery may be needed.",
    ],
    "call": None,
    "source": (
        f"{IFRC}, Fractures and joint injuries: First aid steps and CAUTION; "
        "Open fractures"
    ),
}

# ---------------------------------------------------------------------------
# 8. Head injury
# Source: IFRC 2025, Head, neck and spinal injuries: First aid steps and CAUTION
# ---------------------------------------------------------------------------
HEAD_INJURY = {
    "title": "Head Injury",
    "use_when": (
        "Someone has hit their head and is confused, has lost consciousness even "
        "briefly, has unequal pupils, is vomiting repeatedly, or has fluid from "
        "the ear or nose"
    ),
    "do_now": [
        "Ensure the area is safe.",
        "Access emergency medical services (EMS).",
        "Keep the person as still as possible. If you must move them, support the "
        "head and neck in line with the body at all times.",
        "If the person is unresponsive, open the airway by tilting the head and "
        "lifting the chin. Check for breathing. If not breathing normally, begin CPR.",
        "If the person is breathing and must be moved (e.g. vomiting), use the "
        "log-roll technique to place them in the recovery position.",
        "Control any scalp bleeding by applying gentle pressure around the wound "
        "with a clean dressing — do NOT press directly onto a suspected skull "
        "fracture.",
        "Monitor the person's level of response, pupils and breathing until EMS "
        "arrives.",
    ],
    "do_not": [
        "Do NOT give aspirin or ibuprofen (NSAIDs) — they increase the risk of "
        "intracranial bleeding.",
        "Do NOT press directly onto a depressed skull fracture.",
        "Do NOT leave the person alone or allow them to sleep without monitoring "
        "their level of response.",
        "Do NOT remove a helmet if a spinal injury is suspected.",
    ],
    "call": None,
    "source": (
        f"{IFRC}, Head, neck and spinal injuries: First aid steps and CAUTION; "
        "Concussion and severe TBI; Skull fractures"
    ),
}

# ---------------------------------------------------------------------------
# All eight cards in display order (matches the hazard order in the red-flags
# sheet and the Appendix B3 section of the team plan).
# ---------------------------------------------------------------------------
CARDS: list[dict] = [
    HEAT_ILLNESS,
    DEHYDRATION,
    HYPOTHERMIA,
    LIGHTNING,
    STINGS_ALLERGIC,
    BLEEDING,
    SPRAINS_FRACTURES,
    HEAD_INJURY,
]

