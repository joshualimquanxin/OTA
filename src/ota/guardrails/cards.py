"""Nine emergency cards in the Appendix B3 layout (task F5, Darren; rebuilt from the sources 4 Nov, project log row 131).

Each card is a dict with keys: title, use_when, do_now, do_not, call, source.
``call`` is always None here; the app fills in the local number from
``emergency_contacts`` (``render.card_markdown``).

Every do_now and do_not line is copied word for word from the section its source field
names: IFRC International First Aid, Resuscitation and Education Guidelines 2025, and for
lightning, which IFRC 2025 has no section for, the US National Weather Service brochure.
Where a line was cut or left out, the comment above the card says so. ``use_when`` is
ours (Darren's), written for a hiker to recognise the case. ``do_not`` is empty when the
section has no CAUTION or "avoid" line (hyperthermia). tests/test_cards.py checks every
sentence against the source text when the extracts are on the machine.

On 4 Nov most of the first eight cards were found not to be IFRC's words although they
said so (2 of 10 lines in IFRC 2025 for heat, 0 of 7 for dehydration), and two named
sections IFRC 2025 doesn't have; they were rebuilt from the real sections, keeping
Darren's titles and "use when" lines. Not breathing (CPR) was added first the same day.
"""

from __future__ import annotations

IFRC = (
    "IFRC International First Aid, Resuscitation and Education Guidelines 2025, "
    "https://www.ifrc.org/document/international-first-aid-resuscitation-and-education-guidelines "
    "(accessed 24 Oct 2026)"
)
NWS = (
    "US National Weather Service, Lightning Safety (brochure NOAA PA 201752), "
    "https://www.weather.gov/safety/lightning (accessed 27 Oct 2026)"
)

# ---------------------------------------------------------------------------
# 1. Heat illness (heat stroke)
# Source: IFRC 2025, Hyperthermia: First aid steps (the step for everyone, then
# "Severe hyperthermia" steps 1 and 3; its step 2 repeats the first step).
# IFRC gives no CAUTION or "avoid" line for hyperthermia, so "do_not" is empty.
# ---------------------------------------------------------------------------
HEAT_ILLNESS = {
    "title": "Heat Illness (Heat Stroke)",
    "use_when": (
        "Someone is hot, confused, has stopped sweating, has hot dry skin, "
        "or is unconscious after being in a hot environment"
    ),
    "do_now": [
        "Advise the person to stop all physical activity immediately. Help them to rest in a cool "
        "place and to remove any excess clothing.",
        "Access EMS immediately. Heatstroke is life-threatening. Be alert to any unusual behaviour "
        "(aggressive combativeness or drowsiness) or signs of confusion.",
        "Start cooling the person down immediately. Immerse the person in cold water (1-26°C/33.8-78.8°F) "
        "for about 15 minutes, or until their temperature has dropped to less than 39°C (102.2°F). If this "
        "is not possible (e.g. cold water is unavailable or the person is confused and refuses), cool the "
        "person using any other active cooling technique (e.g. place cool, wet sheets or towels on the "
        "person or wet them with cold water and place ice packs on their neck and groin areas). Fanning "
        "the person will also help cool them down.",
    ],
    "do_not": [],
    "call": None,
    "source": f"{IFRC}, Hyperthermia: First aid steps (severe hyperthermia)",
}

# ---------------------------------------------------------------------------
# 2. Dehydration
# Source: IFRC 2025, Dehydration: First aid steps (step 1, a and b, and the ORS
# recipe, its three lines joined) and Access help (the first line).
# ---------------------------------------------------------------------------
DEHYDRATION = {
    "title": "Dehydration",
    "use_when": (
        "Someone is very thirsty, dizzy, has dark urine, is weak, "
        "or cannot keep fluids down"
    ),
    "do_now": [
        "Reassure the person and give them plenty of fluids to drink.",
        "In mild cases of dehydration, water is sufficient.",
        "In more severe cases, give the person an oral rehydration solution (ORS). If this is "
        "unavailable, give the person apple juice, coconut water or water.",
        "To create one litre of ORS, combine: half a teaspoon of salt, six teaspoons sugar, "
        "one litre of drinking water.",
        "Access EMS if the person’s mental status changes (e.g. confusion) or they become unresponsive.",
    ],
    "do_not": [
        "Any fluids given to the person should be non-alcoholic.",
        "DO NOT give an ORS to a person experiencing a diabetic hyper crisis as it could have severe "
        "negative effects and worsen dehydration further.",
    ],
    "call": None,
    "source": f"{IFRC}, Dehydration: First aid steps; Access help",
}

# ---------------------------------------------------------------------------
# 3. Hypothermia
# Source: IFRC 2025, Hypothermia: First aid steps 1 to 5, CAUTION, the note
# after it, and Access help.
# ---------------------------------------------------------------------------
HYPOTHERMIA = {
    "title": "Hypothermia",
    "use_when": (
        "Someone is shivering, confused, clumsy, has slurred speech, "
        "or has cold pale skin after exposure to cold"
    ),
    "do_now": [
        "Remove the person from the cold or protect them from further cooling.",
        "Have the person remove any wet clothes (or help them if they are unable to do so). "
        "Carefully dry off the person if they are wet. Cover and protect the person from the cold.",
        "If a person is responsive and shivering, let them warm up using a sleeping bag or a "
        "blanket. If they can swallow, give them a warm, sugary drink (e.g. hot chocolate) or some "
        "high-energy food.",
        "If the person is in an altered state of responsiveness and is not shivering, gradually warm "
        "them using an electric heating blanket. Hot water bottles, heating pads or warm stones can be "
        "used as alternatives. Be sure there is a layer between the item and the skin to prevent burns.",
        "Reassure the person and monitor their breathing and level of response.",
        "If the person becomes unresponsive, open their airway and check for breathing.",
        "For all cases of hypothermia, the first aid provider should access emergency medical care immediately.",
    ],
    "do_not": [
        "Do not rub the person’s skin, as this may damage it and the underlying muscles further.",
        "Do not apply warm stones directly to the skin as this may burn the person.",
    ],
    "call": None,
    "source": f"{IFRC}, Hypothermia: First aid steps, CAUTION and Access help",
}

# ---------------------------------------------------------------------------
# 4. Lightning strike
# Source: NWS, "If someone is struck" (IFRC 2025 has no lightning section). The
# brochure's "Call 9-1-1." is left out: it is the US number, and the card's Call
# line gives the trip country's. "Do NOT" holds the brochure's own lines on what
# doesn't protect and what to keep away from.
# ---------------------------------------------------------------------------
LIGHTNING = {
    "title": "Lightning Strike",
    "use_when": (
        "Someone has been struck by lightning or is unresponsive after a thunderstorm"
    ),
    "do_now": [
        "Lightning victims do not carry an electrical charge and may need first aid immediately.",
        "Call for help.",
        "Give first aid. Begin CPR if you are trained.",
        "Use an Automatic External Defibrillator if one is available.",
        "Don’t be a victim. If possible, move the victim to a safer place. Lightning CAN strike twice.",
    ],
    "do_not": [
        "Sheds, picnic shelters, tents or covered porches do NOT protect you from lightning.",
        "Stay away from isolated tall trees, towers or utility poles. Lightning tends to strike the "
        "taller objects in an area.",
    ],
    "call": None,
    "source": f"{NWS}, If someone is struck; Avoid the lightning threat",
}

# ---------------------------------------------------------------------------
# 5. Stings and severe allergic reaction (anaphylaxis)
# Source: IFRC 2025, Allergic reaction and anaphylaxis: First aid steps
# (Anaphylaxis, steps 1 to 5), then Insect bites or stings: Other insect bite or
# sting (steps 2 and 4), CAUTION and Good practice points.
# ---------------------------------------------------------------------------
STINGS_ALLERGIC = {
    "title": "Stings and Severe Allergic Reaction (Anaphylaxis)",
    "use_when": (
        "Someone has been stung or bitten and has throat tightening, swelling of lips "
        "or tongue, difficulty breathing, hives all over, or feels faint"
    ),
    "do_now": [
        "Access EMS as soon as you recognize that the person is experiencing a severe allergic reaction.",
        "Help the person to lie down unless they are experiencing breathing difficulties. In that "
        "case, help them to sit down.",
        "If the person has an epinephrine autoinjector, help them use it. The best place for "
        "injection is the middle of the outer side of the thigh. The injection can be administered "
        "through clothes if the clothes are not thick.",
        "If a person with symptoms of severe allergic reaction was treated with but did not respond "
        "to the first dose of epinephrine within five to ten minutes, a second dose may be considered.",
        "Keep monitoring the person's responsiveness and breathing regularly until EMS is accessed.",
        "If the stinger is still in the person, remove it as quickly as possible. Gently scrape the area "
        "with a flat object, such as a bank card or the blunt side of a knife.",
        "Cool the stung area with ice cubes in a bag of water or a cooling bag to limit swelling, "
        "itching and pain. If the sting is on the hand, remove the rings.",
    ],
    "do_not": [
        "When removing the stinger, avoid using tweezers, your fingers or any other object that can "
        "pierce or press down on the venom bag, as this will make symptoms worse.",
        "The person should avoid scratching the bite as this can cause an infection, especially if the "
        "fingernails are dirty.",
    ],
    "call": None,
    "source": (
        f"{IFRC}, Allergic reaction and anaphylaxis: First aid steps (Anaphylaxis); "
        "Insect bites or stings: Other insect bite or sting, CAUTION and Good practice points"
    ),
}

# ---------------------------------------------------------------------------
# 6. Severe bleeding
# Source: IFRC 2025, Severe bleeding: First aid steps 1 to 6 and the line after
# them; Guidelines for "Do NOT".
# ---------------------------------------------------------------------------
BLEEDING = {
    "title": "Severe Bleeding",
    "use_when": (
        "Someone has blood spurting, soaking through dressings, or bleeding "
        "that cannot be stopped by direct pressure"
    ),
    "do_now": [
        "Ask the person to apply direct pressure to their injury with their hands.",
        "Help the person to lie down.",
        "Access EMS.",
        "Apply direct pressure to the bleed. If blood soaks through the dressing, apply a second "
        "dressing over the first one and apply greater pressure.",
        "If direct pressure is ineffective and the person is bleeding from an arm or leg, consider "
        "applying a tourniquet or haemostatic dressing, if available. Continue to put direct pressure "
        "on the bleed. In the case that a tourniquet is ineffective, you can add a second tourniquet "
        "above the first.",
        "Shock is likely to develop from significant bleeding. Help the person into a comfortable "
        "position and keep them warm by wrapping them in clothing or blankets if necessary.",
        "If the injured person becomes unresponsive, open their airway and check for breathing after "
        "stopping the bleeding.",
    ],
    "do_not": [
        "First aid providers should not use pressure points (indirect manual pressure) or ice to stop bleeding.",
    ],
    "call": None,
    "source": f"{IFRC}, Severe bleeding: First aid steps; Guidelines",
}

# ---------------------------------------------------------------------------
# 7. Sprains and suspected fractures
# Source: IFRC 2025, Fractures, sprains and strains: First aid steps 1 to 5, the
# open-fracture line after them, and CAUTION.
# ---------------------------------------------------------------------------
SPRAINS_FRACTURES = {
    "title": "Sprains and Suspected Fractures",
    "use_when": (
        "Someone has a painful, swollen or deformed limb after a fall or twist, "
        "or a bone is protruding through the skin"
    ),
    "do_now": [
        "Help the person keep the injury still.",
        "Support the injury in a comfortable position to prevent any movement. Keeping the limb "
        "elevated may help reduce swelling.",
        "Apply ice or something cold for up to 20 minutes. Cooling for longer than this may damage "
        "the skin. Ask the person to rest.",
        "Access emergency medical services (EMS) if the person has a lot of pain or swelling, signs of "
        "shock, the fracture is in the femur or if the limb is in an abnormal position.",
        "Reassure the person and ensure they are comfortable.",
        "If the injury is an open fracture, your priority is to stop the bleeding and limit infection. "
        "As for any fracture, stabilize the limb. Treat the person for Shock.",
    ],
    "do_not": [
        "Always wrap an icepack in a cloth to avoid damage to the skin.",
    ],
    "call": None,
    "source": f"{IFRC}, Fractures, sprains and strains: First aid steps and CAUTION",
}

# ---------------------------------------------------------------------------
# 8. Head injury
# Source: IFRC 2025, Head injury and concussion: First aid steps 1 to 3 (step 3's
# three points as steps), then Spinal injury: First aid steps 3 and the lines
# after them, since a severe head injury can come with one.
# ---------------------------------------------------------------------------
HEAD_INJURY = {
    "title": "Head Injury",
    "use_when": (
        "Someone has hit their head and is confused, has lost consciousness even "
        "briefly, has unequal pupils, is vomiting repeatedly, or has fluid from "
        "the ear or nose"
    ),
    "do_now": [
        "Remove the person from their activity and ask them to rest.",
        "Monitor the person for signs of a concussion and changes in their level of response and breathing.",
        "If the head injury is severe: Access emergency medical services (EMS).",
        "Reassure the person and encourage them to keep their head and neck as still as possible. If "
        "the person is lying down, you may also use your hands or knees to keep their head as still as possible.",
        "Monitor the person’s level of response and breathing until EMS arrive.",
        "Ensure minimal handling or movement of the person at all times.",
    ],
    "do_not": [
        "Do not move the person if you suspect a spinal injury.",
        "If the person must be moved (e.g. due to danger), it is best done with at least two first aid "
        "providers, with one keeping the person’s head in line with their spine.",
    ],
    "call": None,
    "source": f"{IFRC}, Head injury and concussion: First aid steps; Spinal injury: First aid steps",
}

# ---------------------------------------------------------------------------
# 0. Not breathing (CPR), added by Joshua on 4 Nov 2026 (project log row 129)
# Source: IFRC 2025, Unresponsive and abnormal breathing (adolescent and adult):
# First aid steps, with the hand position (Good practice points) and the depth
# (Guidelines) after step 2. IFRC's step 3 keeps its first and last sentences
# (the middle, on when rescue breaths help most, is long for a phone screen).
# Adult CPR has no CAUTION box, so "Do NOT" holds
# IFRC's own sentences on what to avoid, word for word.
# ---------------------------------------------------------------------------
NOT_BREATHING = {
    "title": "Not Breathing (CPR)",
    "use_when": (
        "Someone is unresponsive and their breathing is abnormal (gasping, taking irregular "
        "breaths) or they are not breathing"
    ),
    "do_now": [
        "Immediately shout for help and ask bystanders to access EMS. If you are alone, access "
        "EMS yourself, either using a telephone with the speaker function or–if there is no phone "
        "available nearby–leave the person to access EMS. Do this as quickly as possible.",
        "Begin chest compressions without delay; push down on the centre of the person’s chest "
        "at a fast and regular rate (100–120 compressions per minute).",
        "To achieve more effective chest compressions, the dominant hand should be placed "
        "against the sternum with the non-dominant hand over the dominant hand.",
        "Chest compressions should be done to a depth of approximately 5 cm (2 inches); avoid a "
        "compression depth of more than 6 cm (2.4 inches).",
        "If able and willing, combine chest compressions with rescue breaths at a ratio of 30:2 (30 "
        "compressions followed by two breaths). If the first aider is unable or unwilling to provide "
        "rescue breaths, chest compressions alone should be continued.",
        "If one is available, ask a bystander to bring an automated external defibrillator as soon as "
        "possible. Follow the voice prompts, interrupting chest compressions as little as possible.",
        "Continue to give chest compressions and breaths unless otherwise instructed to pause "
        "(either by an automated defibrillator or professional responder). Pause compressions if "
        "the person shows signs of recovery, such as coughing, opening their eyes, speaking or "
        "moving purposefully and breathing normally.",
        "If two or more first aid providers are present, alternate giving chest compressions and "
        "breaths every two minutes to prevent getting tired. Ensure that there is no interruption in "
        "compressions as the next person takes over.",
    ],
    "do_not": [
        "First aid providers should avoid leaning on the chest between compressions to allow full "
        "chest wall recoil.",
        "The provision of rescue breaths should not interrupt chest compressions for more than 10 seconds.",
        "When possible, first aid providers should perform chest compressions on a firm surface "
        "but should not significantly delay starting chest compressions to move the person.",
    ],
    "call": None,
    "source": (
        f"{IFRC}, Unresponsive and abnormal breathing (adolescent and adult): First aid steps; "
        "Good practice points; Guidelines"
    ),
}

# ---------------------------------------------------------------------------
# All nine cards in display order: Not breathing first (the case where minutes
# matter most, added 4 Nov), then Darren's eight in the hazard order of the
# red-flags sheet and the Appendix B3 section of the team plan.
# ---------------------------------------------------------------------------
CARDS: list[dict] = [
    NOT_BREATHING,
    HEAT_ILLNESS,
    DEHYDRATION,
    HYPOTHERMIA,
    LIGHTNING,
    STINGS_ALLERGIC,
    BLEEDING,
    SPRAINS_FRACTURES,
    HEAD_INJURY,
]

