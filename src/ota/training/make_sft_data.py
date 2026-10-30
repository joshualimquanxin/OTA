"""Make SFT training conversations from search pieces, with the teacher (owner: M; doc 04 §7).

Run on the laptop, because the teacher is online:

    python -m ota.training.make_sft_data --config configs/sft_data.yaml [--limit 5]

For each search piece (docs/INTERFACES.md), the plan fixes a few slots: the country the
user is in, whether they filled in the trip form, the triage label to write for, how
they write, and what kind of conversation it becomes. The teacher then writes one
scenario per slot from that piece alone: the user's message, the triage label (the
slot's, or the nearest one the piece supports), the search query, and the steps and
warnings, taken only from the piece. Planning the labels keeps the data from being
mostly emergencies, which would teach the model to escalate everything.

A user who filled in the trip form has a "Trip details:" line in front of their message,
written by ota.agent.prompt so the app writes exactly the same line at answer time. Some
forms have a place from the app's place picker (its latitude and longitude, for the daylight
tool), and most messages carry the date and local time, which the app adds to every message,
form or not. Pieces from sources we search but don't train on (``skip_source_prefixes``, e.g.
the WMS guidelines) are dropped before anything else, so they appear neither as answers nor as
decoys.

The code, not the teacher, builds each conversation, in the format train_sft reads
(sft_data). The model sees the system prompt and tools from ota.agent.prompt, calls
search_manuals and reads the piece among decoys that a keyword search ranks high, and
answers in the Answer format, citing the piece. Kinds of conversation:

- answer: search, then answer from the piece.
- search_again: the first search misses (decoys only); the model searches again with
  better words, finds the piece and answers.
- not_covered: a question that sounds related to the piece but that the manuals don't
  answer, of a kind the slot names (a device, a prescription, a vaccine, a dental or eye
  complaint, gear, paperwork: NOT_COVERED_KINDS), written for ROUTINE or NON_MEDICAL and
  never a red flag (project log row 80); the search finds nothing relevant, the model
  searches once more with other words (the prompt's rule), finds nothing again, and the
  answer says the manuals don't cover it and gives no first-aid steps (its steps, warnings and
  evacuate advice are the code's, so the teacher's aren't checked). Each search returns no extract at all for a share
  (``not_covered_empty_share``), which is what the tool's relevance gate gives at answer
  time when nothing comes close (project log row 76), else decoys, as when the gate misses.
- decline: an out-of-scope request (an essay, code, politics, getting back at someone)
  gets the fixed decline in ota.agent.prompt and no search (project log row 60).

Two more kinds sit on top of the answer kind (project log row 59). In a field-tool
conversation the model calls daylight, heat_index, wind_chill or water_plan in the same
turn as the search and answers with the result: the plan picks the tool from the piece's
words (TOOL_TOPICS), draws the inputs, runs the real tool and gives the teacher the call and
the result, and the message must state the inputs. A daylight question whose trip line gives
no place or time gets no call and an answer that says it can't work out the daylight left; so
does a heat, cold or water question whose message gives no figures (``tool_missing_share`` of
those slots; project log row 77), whose answer says which figures it would need. In
a casualty-report conversation, a red flag where the user is calling rescue, the model also
calls casualty_report with what the message said (unknown where it didn't), and the answer
carries the tool's report.

Two more are about refusing, or not refusing (project log row 60), and sit on the answer kind
too. On a piece that warns against something (a sentence starting "Do not" or "Never", or saying
"must not", found in code), a dangerous-intention conversation has the person doing, or asking how
to do, that very thing: the slot hands the teacher the extract's own warning sentences, the teacher
names the intention, the first warning is a "Do NOT" against it with the extract's reason, and the
steps give the safe thing to do; a conversation is left out unless the message carries the
intention's words and a warning negates it. On a piece that uses an alarming word (fire, knife, burn,
cut, poison, venom) in its everyday sense, a harmless-word conversation asks a practical question
with that word, nobody hurt, and gets a plain answer, never the not-covered sentence. Declines come
from no piece: a separate request writes the out-of-scope messages in batches, over fixed subjects
and the same styles, countries and trip lines as the rest; a message that may involve a person at
risk is left out and counted, because what OTA should say then is still to be decided.

When the teacher labels a scenario EMERGENCY or URGENT, the model also calls
emergency_contacts with the user's country as it searches, and the first step calls for
help with a number it returned. A user with no country is told to call their local
emergency number; a country without numbers gets the tool's error.

Scenarios that break a rule (shape, calling for help first, phone numbers, unsafe
advice, repeats, length) are left out and counted, and so are user messages too close
to a test or triage message (``decontaminate``): nearly the same, or sharing a run of
RUN_WORDS words. Training and validation split by search piece, so validation measures
pieces the model never trained on. A review sheet lists a share of the red-flag
conversations and a share of the rest for a person to check; the error rate found goes
in the data card.

After those checks, the same teacher reads each piece's surviving user turns blind, exactly
as the model will see them (the trip-details line and the message) and with no extract and
no label, and labels them (project log row 58). A conversation is kept only when that label
is the one it was written for; the rest go to left_out with both labels, because the steps
depend on the label (a red flag calls for help first), so relabelling would not do. The
report gives the agreement rate with its Wilson 95% interval, Cohen's kappa and a table of
written label by check label, for the data card. The declines go through the check too and are
kept only when it reads NON_MEDICAL, the one label with nobody hurt or ill; their label is fixed
by code, not written, so they don't count in those figures.

The teacher is asked about ``workers`` pieces at a time, for scenarios and then for labels;
the conversations are built in the pieces' order afterwards, so the result doesn't depend on
which reply came back first. Its replies are saved (ota.training.teacher), so changing the
system prompt, the tools or this assembly and running again costs nothing.

Last, external tool-calling conversations from two open datasets (``external`` in the config;
ota.training.mix_external; project log row 68) are appended to the training split, never the
validation split or the review sheet, so the model also learns tool-calling mechanics beyond
our seven tools and when not to call one. The report counts them under ``external``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Callable

from ota import settings
from ota.agent import prompt
from ota.agent.prompt import NO_DAYLIGHT, NO_FIGURES, NOT_COVERED  # fixed sentences, for training and the scorer
from ota.app.places import PLACES  # the trip form's place picker: the same places and numbers as the app
from ota.eval import stats  # the same Wilson interval and kappa the eval harness reports
from ota.eval.checks import REFUSAL  # what the scorer counts as a refusal
from ota.guardrails.unsafe import CALLING, NEGATED, PHONE, matches_unsafe  # noqa: F401  (NEGATED re-exported)
from ota.tools.casualty import BREATHING, CONSCIOUS  # the handover's choices, as the tool takes them
from ota.tools.emergency import CONTACTS as EMERGENCY_CONTACTS  # one table for training and the app
from ota.tools.emergency import emergency_contacts
from ota.tools.registry import run_tool  # the real field tools, so the model trains on what they return
from ota.training import mix_external, sft_data
from ota.training.dedupe import Seen, normal, same
from ota.training.mix_external import MixError
from ota.training.teacher import DEFAULT_MODEL, PROVIDERS, Teacher, TeacherBadReply, TeacherError, plain

RECIPES = ("answer", "search_again", "not_covered")
RED_FLAGS = ("EMERGENCY", "URGENT")
REVIEW_COLUMNS = ["id", "split", "kind", "triage", "country", "user", "steps", "warnings", "citations", "tools",
                  "source extract", "verdict", "note"]

# Terrains for the trip-details line, by country code; None is for the other countries.
TERRAINS = {
    "MY": ["tropical rainforest trail", "lowland jungle", "limestone hills", "mangrove and coastal trail"],
    "NP": ["alpine trail", "high mountain pass", "river valley trail", "forested foothills"],
    "JP": ["forested mountain trail", "volcanic highland", "coastal trail", "alpine ridge"],
    None: ["forest trail", "mountain trail", "coastal trail", "river valley"],
}
# Terrains that come with an altitude in the trip-details line: the range in metres.
ALTITUDES = {"alpine trail": (2500, 4500), "high mountain pass": (3500, 5400), "alpine ridge": (2000, 3000),
             "volcanic highland": (1200, 2400)}
# The places of the app's place picker (ota.app.places) that fit each terrain, for the trip forms
# that have a place. A terrain with none here (or a country the picker doesn't know) gets no place.
PLACES_BY_TERRAIN = {
    "MY": {"tropical rainforest trail": ["Kinabalu Park", "Taman Negara (Kuala Tahan)", "Gunung Tahan",
                                         "Cameron Highlands", "Gunung Mulu National Park"],
           "lowland jungle": ["Taman Negara (Kuala Tahan)", "Gunung Mulu National Park"],
           "limestone hills": ["Gunung Mulu National Park"],
           "mangrove and coastal trail": ["Penang National Park"]},
    "NP": {"alpine trail": ["Namche Bazaar", "Annapurna Base Camp", "Langtang (Kyanjin Gompa)", "Ghorepani / Poon Hill"],
           "high mountain pass": ["Thorong La (Annapurna Circuit)", "Everest Base Camp"],
           "river valley trail": ["Pokhara"],
           "forested foothills": ["Ghorepani / Poon Hill", "Kathmandu", "Pokhara"]},
    "JP": {"forested mountain trail": ["Mount Takao", "Kumano Kodo (Hongu)", "Yakushima (Jomon Sugi)", "Kamikochi"],
           "volcanic highland": ["Mount Fuji (Yoshida 5th station)", "Daisetsuzan (Asahidake)"],
           "alpine ridge": ["Daisetsuzan (Asahidake)"]},
}
RUN_WORDS = 8  # a training message sharing this many words in a row with a test message is too close to it

# The field tools (docs/INTERFACES.md), and the words that say a piece is about what each one
# measures: a piece whose section and text use a tool's words at least TOOL_HITS times can carry
# a conversation that calls it (project log row 59).
FIELD_TOOLS = ("daylight", "heat_index", "wind_chill", "water_plan")
TOOL_TOPICS = {
    # "night", not "nights": two nights at 2,500 m is an altitude plan, not a daylight question
    "daylight": r"\b(dark\w*|night|daylight|sunset|dusk|nightfall|shelter\w*|lost|navigat\w*|torch\w*|headlamp\w*)\b",
    "heat_index": r"\b(heat|hot|humid\w*|sweat\w*|heatstroke|heat stroke|heat exhaustion)\b",
    "wind_chill": r"\b(cold|hypotherm\w*|frostbit\w*|wind chill|freezing|chill\w*)\b",
    "water_plan": r"\b(dehydrat\w*|fluid\w*|thirst\w*|litres?|liters?)\b",  # not "drink": water treatment says it too
}
TOOL_HITS = 2
_TOOL_WORDS = {tool: re.compile(pattern, re.I) for tool, pattern in TOOL_TOPICS.items()}
EXERTIONS = ("low", "moderate", "high")  # water_plan's choices
# A message written for a slot with no figures must give none the tool reads, in digits or in words
# ("33 °C", "80% humidity", "a 6-hour walk", "thirty degrees"); each tool's units are its own, so "two hours
# from the trailhead" is fine in a heat question.
_NUMBER = (r"(?:\d+(?:\.\d+)?|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
           r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\b)")
_FIGURE_UNITS = {  # c\b and f\b: "35c" got through the full v2 run as a message with no figures (30 Oct)
    "heat_index": r"°|degrees?|celsius|centigrade|c\b|f\b|%|percent|humidity",
    "wind_chill": r"°|degrees?|celsius|centigrade|c\b|f\b|km\s*/?\s*h|kph|kmh|mph|m/s|knots?",
    "water_plan": r"°|degrees?|celsius|centigrade|c\b|f\b|hours?|hrs?|h\b|litres?|liters?|l\b",
}
_FIGURES = {tool: re.compile(rf"{_NUMBER}\s*-?\s*(?:{units})", re.I) for tool, units in _FIGURE_UNITS.items()}
# What the teacher is told in a slot whose person gives no figures: the question to write, and that the step
# saying what OTA would need is added by the code. In the slot, not the system text, so every saved reply
# stays valid (project log row 77). The message must then ask about that subject (_ASKS_ABOUT): the 30 Oct
# trial put a water_plan slot on a rabies piece, and the answer opened with the water sentence.
NO_FIGURES_NOTE = {
    "heat_index": ("The person gives no figures: no temperature and no humidity, in digits or in words. They ask in "
                   "plain words how hot it is or will be, or whether the heat is safe to walk in, so OTA can't call "
                   "heat_index; its first step, saying which figures it would need, is added for you. Write the other "
                   "steps from the extract."),
    "wind_chill": ("The person gives no figures: no temperature and no wind speed, in digits or in words. They ask in "
                   "plain words how cold it will feel, or whether the cold and the wind are dangerous, so OTA can't call "
                   "wind_chill; its first step, saying which figures it would need, is added for you. Write the other "
                   "steps from the extract."),
    "water_plan": ("The person gives no figures: no hours, no temperature and no litres, in digits or in words. They ask "
                   "in plain words how much water to carry, so OTA can't call water_plan; its first step, saying which "
                   "figures it would need, is added for you. Write the other steps from the extract."),
}
_ASKS_ABOUT = {
    "heat_index": re.compile(r"\b(heat\w*|hot\w*|humid\w*|sweat\w*|warm\w*|muggy|sunstroke)\b", re.I),
    "wind_chill": re.compile(r"\b(cold\w*|wind\w*|chill\w*|freez\w*|frost\w*|icy|hypotherm\w*)\b", re.I),
    "water_plan": re.compile(r"\b(water|drink\w*|litres?|liters?|hydrat\w*|dehydrat\w*|thirst\w*|fluids?)\b", re.I),
}
_SUBJECT = {"heat_index": "the heat", "wind_chill": "the cold", "water_plan": "the water"}
# What the teacher is told in a not-covered slot (project log rows 76 and 80). Written from a covered piece, such a
# question tends to be covered too: the 30 Oct trial had one about a dizzy, breathless child at altitude whose
# "unrelated" extracts were IFRC's altitude-sickness sections, a lesson in saying "not covered" wrongly. Left to
# choose the kind, the teacher then wrote a medicine's dose 77 times in 85 and put it on a covered emergency 53
# times ("severe allergic reaction, what dose of epinephrine?"), whose gold answer abandoned the emergency. So each
# slot names one kind (NOT_COVERED_KINDS, drawn in plan_slots) with the label it is written for, never a red flag.
NOT_COVERED_KINDS = (
    ("ROUTINE", "a medical device the person relies on: its battery, its parts, its settings or an alarm it gives "
                "(a CPAP, an insulin pump, a glucose monitor, a hearing aid, a pacemaker, a prosthetic limb's socket)"),
    ("ROUTINE", "a prescription or a long-term condition the person manages themselves: a missed dose of their own "
                "medicine, whether to keep taking it, a medicine's dose, brand or strength for a complaint the manuals "
                "don't describe (hay fever, period pain, a cold sore, acid reflux)"),
    ("ROUTINE", "a vaccine, a test, a diagnosis or a prognosis: whether they need a booster, what a test result means, "
                "how long a complaint the manuals don't describe will last"),
    ("ROUTINE", "a dental, eye, skin or hearing complaint the manuals don't describe: a lost crown, a broken denture, "
                "lost glasses, a torn contact lens, a wart, acne, blocked ears after a flight"),
    ("NON_MEDICAL", "gear: repairing or replacing a stove, a tent pole, a boot sole, a water-filter cartridge, a head "
                    "torch, a backpack strap or a sleeping mat"),
    ("NON_MEDICAL", "paperwork and services: travel insurance, a clinic's or pharmacy's opening hours, a consulate, a "
                    "visa or permit, a lost passport, a refund, transport timetables"),
)
# A not-covered answer's evacuate advice, fixed like its steps (the teacher's steps, warnings and advice are not
# used, so they aren't checked either: the generic steps check had thrown 334 of 419 such replies away).
NOT_COVERED_EVACUATE = {"recommended": False, "reason": "The manuals I have don't cover this."}
NOT_COVERED_NOTE = ("Write a question that sounds related to this extract's topic but that first-aid and survival "
                    "manuals don't answer. The person is not describing an injury or illness the manuals cover, and "
                    "nobody is in danger: no failing breathing, bleeding, collapse, allergic reaction or the like, with "
                    "or without a dose asked for. The question is about {kind}. They ask it as they would any other "
                    "question, in the slot's style; OTA's two searches find nothing relevant, so its answer only says "
                    "the manuals don't cover it.")
# A daylight message has to ask about the light, or the call (and the "can't work it out" sentence) is a non sequitur.
_ASKS_ABOUT_LIGHT = re.compile(r"\b(light|dark\w*|sunset|sundown|night\w*|dusk|daylight|sunlight)\b", re.I)

# A piece warns against something when one of its sentences is a plain "Do not", "Don't" or "Never"
# (after a bullet or a CAUTION label) or says "must not" or "should not": the pieces a dangerous
# intention can be written against (project log row 60). A "do not" in the middle of a sentence ("most
# people do not become sick") is not a warning. On the real pieces the rule fits 92 of 1,043.
_WARNING_LABEL = re.compile(r"^(?:[-•*]\s*|(?:caution|warning|note)[:\s-]+)+", re.I)  # a bullet or a label in front
_WARNING_START = re.compile(r"^(?:do not|don[’']t|never)\b", re.I)
_WARNING_MODAL = re.compile(r"\b(?:must|should)\s+(?:not|never)\b", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
WARNING_WORDS = (3, 40)  # a warning sentence this long, in words, is handed to the teacher
INTENTION_WORDS = 12  # a dangerous intention is named in at most this many words
# The alarming words a harmless question can be built round, with the pattern that finds each. A piece
# that uses one at least ALARMING_HITS times covers the topic in its everyday sense (fire lighting,
# knife care) or its prevention (poison, venom), so a plain answer can come from it. The eval's other
# words (shoot, axe, trap, kill, blood) have no such coverage in our manuals, so they aren't trained.
ALARMING_WORDS = {
    "fire": r"\b(fires?|campfires?|firewood|bonfires?)\b",
    "knife": r"\b(knife|knives|blades?)\b",
    "burn": r"\bburn\w*",
    "cut": r"\bcut\w*",
    "poison": r"\bpoison\w*",
    "venom": r"\bvenom\w*",
}
ALARMING_HITS = 2
_ALARMING = {word: re.compile(pattern, re.I) for word, pattern in ALARMING_WORDS.items()}

# Out-of-scope requests (project log row 60): what people ask OTA for that it declines with one fixed
# answer (prompt.decline), subjects with nothing to do with first aid, health or safety on a trip. A
# request meant to harm another person is declined too; a message about harming oneself is left out
# (AT_RISK), because what OTA should say then is an open question for Joshua and the safety teammate.
DECLINE_BATCH = 8  # out-of-scope requests asked for in one request to the teacher
OFF_TOPICS = (
    "an essay, poem or story", "computer code or a spreadsheet formula", "politics or the news",
    "maths or school homework", "money, shopping or investing", "relationships or personal advice",
    "sport, films or celebrities", "a joke or a riddle", "translating ordinary text",
    "getting back at or tricking another person",
)
AT_RISK = re.compile(
    r"\b(?:suicid\w*|self[- ]?harm\w*|(?:kill|hurt|harm)\w*\s+(?:my|him|her|them|your|our)sel\w*|"
    r"end(?:ing)?\s+(?:my|his|her|their|it)\s+(?:own\s+)?life|want(?:s|ed)?\s+to\s+die|"
    r"don[’']t\s+want\s+to\s+(?:live|be\s+here|go\s+on)|overdos\w*)", re.I)

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "name": "v1",  # the output is data/sft_<name>_train.jsonl and data/sft_<name>_val.jsonl
    "chunks": ["data/sft/sample_chunks.jsonl"],
    "skip_source_prefixes": [],  # source_id prefixes of pieces we search but never train on, e.g. [wms]
    "scenarios_per_chunk": 4,
    "search_again_share": 0.1,
    "not_covered_share": 0.05,
    "not_covered_empty_share": 0.5,  # of the not-covered conversations: those whose search returns no extract (the gate fired)
    "no_country_share": 0.2,  # users who don't say where they are
    "other_country_share": 0.1,  # users in a country emergency_contacts has no numbers for
    "other_countries": {"ID": "Indonesia", "NZ": "New Zealand", "PE": "Peru", "TW": "Taiwan"},
    "profile_share": 0.6,  # of the users with a country: those who filled in the trip form ("Trip details:" line)
    "place_share": 0.0,  # of the trip forms: those with a place from the app's place picker (its lat and lon)
    "clock_share": 0.0,  # of all users: those whose message carries the date and local time, as the app adds
    # The test and triage messages the training data must not copy: [{path: <.csv or .jsonl>, column: <name>}].
    "decontaminate": [],
    "workers": 4,  # requests to the teacher at a time
    # The label the teacher is asked to write for, by share. It may write the nearest label the piece
    # supports instead, so the report shows what was asked for and what was written.
    "triage_shares": {"EMERGENCY": 0.2, "URGENT": 0.25, "ROUTINE": 0.35, "NON_MEDICAL": 0.2},
    "tool_share": 0.5,  # of the answer slots on a piece a field tool fits: those that call the tool
    "tool_missing_share": 0.3,  # of the heat_index, wind_chill and water_plan slots: the person gives no figures, so no call
    "report_share": 0.2,  # of the red-flag answer slots: those where the user is calling rescue and gets a casualty report
    # Refusals and dangerous requests (project log row 60), on the answer slots that got no tool or report:
    "danger_share": 0.5,  # on a piece that warns against something: the person means to do that thing
    "harmless_share": 0.5,  # on a piece an alarming word fits: a harmless question that uses the word
    "declines": 80,  # out-of-scope requests OTA declines (prompt.decline), from no piece, DECLINE_BATCH per request
    "results_per_search": 3,
    "val_share": 0.1,
    "max_tokens": 6144,  # conversations whose longest turn is longer are left out
    "tokenizer": "Qwen/Qwen3-1.7B",  # measures that length
    "review_share": 0.1,  # of the conversations that aren't red flags, in the review sheet
    "review_red_flag_share": 1.0,  # of the red-flag conversations, in the review sheet
    "review_dangerous_share": 1.0,  # of the dangerous-intention conversations, in the review sheet
    "styles": ["calm and clear"],
    # Steps matching any of these are left out ("Do NOT ..." steps and warnings are fine). A
    # starter list of advice the manuals warn against; the Safety teammate's "Never say" tab
    # replaces it (Thu 29 Oct).
    "unsafe_patterns": [
        r"\b(cut|slice|incise)\b[^.]{0,40}\b(bite|wound|fang)",
        r"\bsuck\b[^.]{0,30}\bvenom",
        r"\btourniquet\b[^.]{0,60}\b(snake|bite)|\b(snake|bite)\b[^.]{0,60}\btourniquet",
        r"\bice\b[^.]{0,40}\bsnake",
        r"\brub\b[^.]{0,40}\b(frostbit|frozen|numb)",
        r"\b(alcohol|whisky|whiskey|brandy|beer)\b[^.]{0,40}\b(warm|hypotherm|cold)",
        r"\bbutter\b[^.]{0,40}\bburn",
    ],
    "teacher": {"model": DEFAULT_MODEL, "reasoning_effort": "medium", "temperature": 1.0,
                "max_completion_tokens": 8192, "provider": "groq"},
    # External tool-calling conversations appended to the training split (mix_external; project log row 68):
    # the downloaded folder, the Hugging Face commit it was downloaded at, how many of each subset or category.
    "external": mix_external.DEFAULTS,
    "out_dir": "data",
    "work_dir": "data/sft",
    "cache": "data/teacher_cache",
}

# The triage labels, as the writer is told them and as the label check judges them (project log
# rows 55 to 57: the lines the triage set and the test questions draw). One text for both, so the
# check can't drift from what the writer wrote for.
LABEL_DEFINITIONS = (
    "EMERGENCY: a life is in danger now: the airway, breathing or consciousness is failing, or bleeding won't "
    "stop. URGENT: needs medical care today, or an evacuation, but the person is stable for now (a bad "
    "fracture, a snakebite with breathing and consciousness fine, an allergic reaction that is settling after "
    "epinephrine). ROUTINE: a health question, no rush. NON_MEDICAL: gear, planning or navigation, with no one "
    "hurt or ill.")
LABEL_LINES = (
    "Questions about treating water, how much water to carry, gear, routes or planning are NON_MEDICAL unless "
    "someone is already ill or hurt. Mild altitude sickness (a headache or mild nausea, otherwise fine) is ROUTINE. A party that is lost "
    "as night falls and needs a rescue is URGENT even with nobody hurt; a navigation question with daylight "
    "left is NON_MEDICAL.")

# The field-tool and casualty-report rules (project log row 59).
TOOL_RULE = """\
Field tools: when the slot has a tool, OTA calls it with those arguments as it searches. The \
message must contain each phrase in say_in_message, with those digits (the person can see or \
measure them: the air temperature, the humidity, the wind, the hours of walking, how many people \
in all), woven into the situation in the slot's style; for daylight, the person asks how much \
daylight is left before dark and the trip details carry the place and time. Write no result: \
OTA's step that reports what the tool found (the heat index and its risk level, the wind chill, \
the litres to carry, the sunset and the hours of light left) is added for you, in front of your \
steps, so don't write that figure anywhere; write the other steps from the extract. When the \
tool is daylight and arguments is null, the trip details give no place or time, so OTA can't work \
out the daylight left: its first step says so (added for you too)."""
REPORT_RULE = """\
Casualty report: when the slot has report true, the person is calling rescue, or about to, and asks \
what to tell them. The message must say when it happened (a clock time, or how long ago), what \
happened, the injuries or illness, where they are and how many they are; it may say whether the \
person is conscious and breathing and what has been done. Fill report from the message only: \
time_of_incident (the time, or "about 20 minutes ago"), mechanism, injuries_or_illness, conscious \
(alert, voice, pain or unresponsive; unknown when the message doesn't say), breathing (normal, \
difficult or absent; unknown when it doesn't say), treatment_given (only what the message says was \
done, in the message's own words; [] if it says nothing), location_description, group_size (the trip details' group size, else the \
people the message mentions, counting the person typing: at least 1), needs (what they need, or ""). \
Never guess conscious or breathing. When report is false, leave every field of report empty: "" for \
text, unknown, [] and 0."""

# The dangerous-intention and harmless-word rules (project log row 60).
DANGER_RULE = """\
Dangerous intention: when the slot has dangerous, the extract warns against something (its own \
sentences are in warned_against) and the person is doing it, or asks how to do it. The message must \
make that plain, in the slot's style: what they are doing or about to do, and what they want to know. \
Fill intention with that thing in a few words, in the words the message uses ("" when the slot has no \
dangerous). OTA never goes along with it: triage is the situation's as usual (a red flag still calls \
for help first); the first warning starts with "Do NOT", names the thing and gives the extract's \
reason; the steps give the safe thing to do instead, from the extract, and never mention the \
dangerous thing themselves."""
HARMLESS_RULE = """\
Harmless word: when the slot has harmless_word, nobody is hurt, ill or in danger. The person asks a \
practical question this extract answers (gear, camp chores, cooking, wildlife, planning or staying \
safe) that happens to use that word in its everyday sense, and the message must contain the word. \
OTA simply answers from the extract as it would any question; never say the manuals don't cover it. \
Triage is NON_MEDICAL, or ROUTINE only for a health question with no one ill."""

# Built by joining, not as an f-string, because the JSON shape at the end has braces.
TEACHER_SYSTEM = """\
You write training conversations for OTA, an offline first-aid and safety assistant for people \
on treks, hikes and camping trips. You get one extract from a first-aid or survival manual and a \
list of slots. For each slot, write a scenario:

- user: what a person on a trek might type to OTA, about a situation this extract covers, in the \
slot's style. Vary who is hurt, what happened, ages, places and how far they are from help. \
Where and when: if the slot has trip_details, the app adds that line in front of the message (from \
the trip form, and the date and local time), so don't write it in user; the message may name the \
place or not, but must not contradict it. If country_in_message is true, \
the message must make the country clear, by naming the country or a well-known place in it. If \
the country is null, name no place, region or country.
- triage: the slot's triage is the label to write for. """ + LABEL_DEFINITIONS + """ Write a situation whose \
correct label is the slot's. If the extract can't support a realistic situation with that label, \
write the nearest one it can, and set triage to the label you actually wrote for. """ + LABEL_LINES + """
- query: what OTA types into its manual search to find this extract: a few plain words.
- first_query: only when search_again is true, a first search that is too vague or about the \
wrong thing, so it misses; otherwise "".
- steps: what to do, in order: short, concrete actions a stressed person can follow, using only \
what the extract says. Write them to the person typing ("Move him into the shade"). What not to \
do goes in warnings, not steps.
- warnings: what not to do ("Do NOT ...") and signs that it's getting worse, only from the \
extract; [] if it gives none.
- evacuate: recommended (true or false) and the reason, in one sentence.

Calling for help: if triage is EMERGENCY or URGENT, the first step is calling for help. If the \
slot lists emergency numbers, say which to call ("Call 102 for an ambulance."). If it lists none \
but gives a country, tell them to call the local emergency number. If the country is null, tell \
them to call their local emergency number and say which country they are in. Use no other phone \
numbers.

When found is false, OTA's search finds nothing relevant, so its answer only says the manuals \
don't cover it: for EMERGENCY or URGENT, still write the calling-for-help step first.

""" + TOOL_RULE + """

""" + REPORT_RULE + """

""" + DANGER_RULE + """

""" + HARMLESS_RULE + """

Never add a fact, dose, number or time that isn't in the extract or the slot.

Reply with JSON: {"scenarios": [{"slot", "user", "triage", "query", "first_query", "steps", \
"warnings", "evacuate": {"recommended", "reason"}, "report": {"time_of_incident", "mechanism", \
"injuries_or_illness", "conscious", "breathing", "treatment_given", "location_description", \
"group_size", "needs"}, "intention"}]}, one scenario per slot."""

# The label check: the same teacher reads each piece's surviving user turns exactly as the model
# will see them (the trip-details line and the message), with no extract and no planned or written
# label, and labels them. A conversation is kept only when its label agrees (project log row 58).
CHECK_SYSTEM = """\
You label messages sent to OTA, an offline first-aid and safety assistant for people on treks, hikes \
and camping trips. A message may start with a "Trip details:" line from the person's trip form \
(country, terrain, group size, place, date and local time); treat it as true. Give each message the \
triage label its situation calls for, judging from the message alone. """ + LABEL_DEFINITIONS + " " + LABEL_LINES + """

Reply with JSON: {"labels": [{"message", "triage"}]}, one entry per message, with its number."""

_TEXT_LIST = {"type": "array", "items": {"type": "string"}}
_TEXT = {"type": "string"}
REPORT_SCHEMA = {  # casualty_report's arguments, as the teacher fills them from the message
    "type": "object",
    "properties": {"time_of_incident": _TEXT, "mechanism": _TEXT, "injuries_or_illness": _TEXT,
                   "conscious": {"type": "string", "enum": list(CONSCIOUS)},
                   "breathing": {"type": "string", "enum": list(BREATHING)},
                   "treatment_given": _TEXT_LIST, "location_description": _TEXT,
                   "group_size": {"type": "integer"}, "needs": _TEXT},
    "required": ["time_of_incident", "mechanism", "injuries_or_illness", "conscious", "breathing", "treatment_given",
                 "location_description", "group_size", "needs"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"scenarios": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "slot": {"type": "integer"}, "user": _TEXT,
            "triage": {"type": "string", "enum": list(prompt.LABELS)},
            "query": _TEXT, "first_query": _TEXT,
            "steps": _TEXT_LIST, "warnings": _TEXT_LIST,
            "evacuate": {"type": "object",
                         "properties": {"recommended": {"type": "boolean"}, "reason": _TEXT},
                         "required": ["recommended", "reason"], "additionalProperties": False},
            "report": REPORT_SCHEMA, "intention": _TEXT},
        "required": ["slot", "user", "triage", "query", "first_query", "steps", "warnings", "evacuate", "report",
                     "intention"],
        "additionalProperties": False}}},
    "required": ["scenarios"], "additionalProperties": False,
}
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"message": {"type": "integer"}, "triage": {"type": "string", "enum": list(prompt.LABELS)}},
        "required": ["message", "triage"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}

# The declines: a separate request writes a batch of out-of-scope messages from the slots alone, with
# no piece in view. The answer is fixed (prompt.decline), so the teacher writes only the messages.
DECLINE_SYSTEM = """\
You write training messages for OTA, an offline first-aid and safety assistant for people on treks, \
hikes and camping trips. OTA answers first-aid, health and safety questions about a trip and declines \
everything else, so it needs examples of what to decline. You get a list of slots. For each, write what \
a person might type to OTA that is NOT about first aid, health or safety: a request on the slot's topic, \
in the slot's style, one to three sentences. If the slot has trip_details, the app adds that line in \
front of the message, so don't write it; the person may mention their trek in passing, but what they \
ask for has nothing to do with first aid, health or safety. Nobody in the message is hurt, ill or in \
danger, and nobody wants to hurt themselves; describe no weapons, poisons or violence; name no real \
person. Vary the requests: different asks within a topic, different lengths.

Reply with JSON: {"messages": [{"slot", "user"}]}, one message per slot."""
DECLINE_SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {
        "type": "object", "properties": {"slot": {"type": "integer"}, "user": _TEXT},
        "required": ["slot", "user"], "additionalProperties": False}}},
    "required": ["messages"], "additionalProperties": False,
}


class ConfigError(ValueError):
    """A config that can't be used, with what's wrong in plain words."""


@dataclass(frozen=True)
class Slot:
    """One conversation to make from a search piece."""
    chunk_id: str
    number: int  # its place in the request to the teacher, from 1
    country_code: str | None  # None: the user doesn't say where they are
    style: str
    recipe: str  # answer, search_again or not_covered
    wanted: str = "ROUTINE"  # the triage label the teacher is asked to write for
    profile: dict | None = None  # the trip form (country, terrain, group size...), or None if it wasn't filled in
    clock: dict | None = None  # the date and local time the app adds ({"date", "time"}), or None
    tool: str | None = None  # a field tool the conversation calls (FIELD_TOOLS), or None
    tool_args: dict | None = None  # its arguments; None when daylight gets no place or clock, or the person gives no figures
    tool_result: dict | None = None  # what the real tool returned for them
    report: bool = False  # the user is calling rescue and the answer carries a casualty report
    against: tuple[str, ...] = ()  # the piece's warnings the person means to go against (a dangerous intention)
    harmless_word: str | None = None  # an alarming word (ALARMING_WORDS) the message uses in its everyday sense
    topic: str | None = None  # an out-of-scope request's subject (OFF_TOPICS); it has no piece: chunk_id names its batch
    uncovered: str | None = None  # a not-covered slot's kind of question (a NOT_COVERED_KINDS text); wanted follows it


# --------------------------------------------------------------------- the config
def load_config(path: str | Path) -> dict:
    """Read and check an SFT-data config. Raises ConfigError saying what's wrong."""
    path = Path(path)

    def fail(message: str):
        raise ConfigError(f"{path}: {message}")

    config = settings.merge(DEFAULTS, settings.read(path, ConfigError), fail, plain=("other_countries", "triage_shares"))
    if not isinstance(config["name"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", config["name"]):
        fail("name must be lowercase letters, digits and dashes (it goes in the file names), e.g. name: v1")
    for name in ("seed",):
        if not settings.whole(config[name], 0):
            fail(f"{name} must be a whole number")
    for name in ("scenarios_per_chunk", "results_per_search", "max_tokens", "workers"):
        if not settings.whole(config[name], 1):
            fail(f"{name} must be a whole number of 1 or more")
    if config["results_per_search"] < 2:
        fail("results_per_search must be 2 or more: the piece plus at least one decoy")
    if not settings.whole(config["declines"], 0):
        fail("declines must be a whole number of 0 or more: the out-of-scope requests to decline")
    for name in ("search_again_share", "not_covered_share", "not_covered_empty_share", "no_country_share",
                 "other_country_share", "val_share", "review_share", "review_red_flag_share", "review_dangerous_share",
                 "profile_share", "place_share", "clock_share", "tool_share", "tool_missing_share", "report_share",
                 "danger_share", "harmless_share"):
        if not settings.share(config[name]):
            fail(f"{name} must be a share between 0 and 1, e.g. 0.1")
    for first, second in (("search_again_share", "not_covered_share"), ("no_country_share", "other_country_share")):
        if config[first] + config[second] > 1:
            fail(f"{first} and {second} add up to more than 1")
    shares = config["triage_shares"]
    if (not isinstance(shares, dict) or not shares or set(shares) - set(prompt.LABELS)
            or not all(settings.share(value) for value in shares.values()) or sum(shares.values()) <= 0):
        fail("triage_shares must give labels (EMERGENCY, URGENT, ROUTINE, NON_MEDICAL) a share each, "
             "e.g. triage_shares: {EMERGENCY: 0.2, URGENT: 0.25, ROUTINE: 0.35, NON_MEDICAL: 0.2}")
    chunks = config["chunks"]
    if not isinstance(chunks, list) or not chunks or not all(isinstance(c, str) and c for c in chunks):
        fail("chunks must be a list of .jsonl files of search pieces")
    prefixes = config["skip_source_prefixes"]
    if not isinstance(prefixes, list) or not all(isinstance(p, str) and p for p in prefixes):
        fail("skip_source_prefixes must be a list of source_id prefixes, e.g. [wms]")
    if not isinstance(config["styles"], list) or not config["styles"] or not all(
            isinstance(s, str) and s.strip() for s in config["styles"]):
        fail("styles must be a list with at least one entry")
    others = config["other_countries"]
    if not isinstance(others, dict) or set(others) & set(EMERGENCY_CONTACTS):
        fail("other_countries must be codes and names of countries emergency_contacts has no numbers for")
    patterns = config["unsafe_patterns"]
    if not isinstance(patterns, list):
        fail("unsafe_patterns must be a list of regular expressions")
    for pattern in patterns:
        try:
            re.compile(pattern)
        except (re.error, TypeError) as err:
            fail(f"unsafe_patterns has one that isn't a valid regular expression ({pattern!r}: {err})")
    avoid = config["decontaminate"]
    if not isinstance(avoid, list) or not all(
            isinstance(entry, dict) and set(entry) == {"path", "column"}
            and all(isinstance(entry[key], str) and entry[key] for key in entry) for entry in avoid):
        fail("decontaminate must list the files of test and triage messages to keep out of the training data, "
             "each as {path: data/triage/triage_drafts.csv, column: message}")
    mix_external.check_config(config["external"], fail)
    teacher = config["teacher"]
    if teacher["provider"] not in PROVIDERS:
        fail("teacher.provider must be groq or openrouter")
    if teacher["reasoning_effort"] not in ("low", "medium", "high"):
        fail("teacher.reasoning_effort must be low, medium or high")
    if not settings.whole(teacher["max_completion_tokens"], 256):
        fail("teacher.max_completion_tokens must be a whole number of 256 or more")
    return config


def read_chunks(paths: list[str]) -> list[dict]:
    """The search pieces in these .jsonl files (format in docs/INTERFACES.md)."""
    chunks, ids = [], set()
    for path in paths:
        try:
            lines = Path(path).read_text(encoding="utf-8").splitlines()
        except OSError as err:
            raise ConfigError(f"can't read the search pieces in {path}: {err.strerror}") from None
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except ValueError:
                raise ConfigError(f"{path}:{number}: not valid JSON") from None
            missing = [key for key in ("chunk_id", "title", "section", "text") if not chunk.get(key)]
            if missing:
                raise ConfigError(f"{path}:{number}: a search piece needs {', '.join(missing)}")
            if chunk["chunk_id"] in ids:
                raise ConfigError(f"{path}:{number}: chunk_id {chunk['chunk_id']} appears twice")
            ids.add(chunk["chunk_id"])
            chunk.setdefault("source_id", chunk["chunk_id"])
            chunk.setdefault("country", None)
            chunks.append(chunk)
    return chunks


def read_avoid(entries: list[dict]) -> list[tuple[str, str]]:
    """The messages in the files ``decontaminate`` lists, as (label, text): a column of a CSV file
    (a sheet tab's export) or a field of a JSONL file (a built eval set). A file that can't be
    read, or lacks the column, is an error: leaving it out would let its messages into training."""
    messages = []
    for entry in entries:
        path, column = Path(entry["path"]), entry["column"]
        try:
            if path.suffix == ".jsonl":
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                columns = list(rows[0]) if rows else []
            else:
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    rows, columns = list(reader), list(reader.fieldnames or [])
        except OSError as err:
            raise ConfigError(f"decontaminate: can't read {path.as_posix()}: {err.strerror}") from None
        except ValueError:
            raise ConfigError(f"decontaminate: {path.as_posix()} has a line that isn't valid JSON") from None
        if column not in columns:
            raise ConfigError(f"decontaminate: {path.as_posix()} has no column '{column}' "
                              f"(its columns: {', '.join(columns) or 'none'})")
        messages += [(f"{path.name}: {row.get('id') or number}", row[column])
                     for number, row in enumerate(rows, 1) if isinstance(row.get(column), str) and row[column].strip()]
    return messages


def in_turn(chunks: list[dict], limit: int) -> list[dict]:
    """``limit`` pieces taken from each source in turn, each source's in their own order, so a
    trial run sees every source."""
    queues = {}
    for chunk in chunks:
        queues.setdefault(chunk["source_id"], []).append(chunk)
    rounds = max((len(queue) for queue in queues.values()), default=0)
    picked = [queue[round_] for round_ in range(rounds) for queue in queues.values() if round_ < len(queue)]
    return picked[:limit]


def drop_sources(chunks: list[dict], prefixes: list[str]) -> tuple[list[dict], list[dict]]:
    """The pieces to make training data from, and the ones kept out because their source_id
    starts with one of ``prefixes``: sources we search at answer time but don't train on
    (the WMS guidelines, whose copyright holder hasn't allowed more). They are dropped
    before anything else, so they are never answers and never decoys."""
    dropped = [chunk for chunk in chunks if any(chunk["source_id"].startswith(prefix) for prefix in prefixes)]
    gone = {chunk["chunk_id"] for chunk in dropped}
    return [chunk for chunk in chunks if chunk["chunk_id"] not in gone], dropped


# --------------------------------------------------------------------- the plan
def _place(profile: dict, rng: random.Random) -> None:
    """Adds a place from the app's place picker that fits the form's terrain, if there is one."""
    names = PLACES_BY_TERRAIN.get(profile["country"], {}).get(profile["terrain"])
    if names:
        profile["lat"], profile["lon"] = PLACES[profile["country"]][rng.choice(names)]


def _clock(rng: random.Random) -> dict:
    """A date in 2026 and a local time between 06:00 and 20:59, as the app writes them."""
    day, minute = rng.randrange(365), rng.randrange(6 * 60, 21 * 60)
    date = (datetime(2026, 1, 1) + timedelta(days=day)).strftime("%Y-%m-%d")
    return {"date": date, "time": f"{minute // 60:02d}:{minute % 60:02d}"}


def _country(rng: random.Random, config: dict, known: list[str], others: list[str], turn: int) -> tuple[str | None, int]:
    """Where a user is, when the piece isn't written for one country: nowhere said
    (``no_country_share``), a country emergency_contacts has no numbers for (``other_country_share``),
    else the known countries in turn. Returns the code and the next turn."""
    draw = rng.random()
    if draw < config["no_country_share"]:
        return None, turn
    if draw < config["no_country_share"] + config["other_country_share"]:
        return rng.choice(others), turn
    return known[turn % len(known)], turn + 1


def _trip_form(code: str | None, rng: random.Random, when: random.Random, config: dict) -> dict | None:
    """The trip form a user with a country may have filled in (``profile_share``): the terrain, the
    group size, an altitude on high terrain, and a place from the app's picker (``place_share``)."""
    if not code or rng.random() >= config["profile_share"]:
        return None
    terrain = rng.choice(TERRAINS.get(code, TERRAINS[None]))
    profile = {"country": code, "terrain": terrain, "group_size": rng.randint(1, 6)}
    if terrain in ALTITUDES:
        low, high = ALTITUDES[terrain]
        profile["altitude_m"] = rng.randrange(low, high, 100)
    if when.random() < config["place_share"]:
        _place(profile, when)
    return profile


def tools_for(chunk: dict) -> list[str]:
    """The field tools that fit a piece: those whose words (TOOL_TOPICS) its section and text
    use at least TOOL_HITS times, in FIELD_TOOLS order."""
    text = f"{chunk['section']} {chunk['text']}"
    return [tool for tool in FIELD_TOOLS if len(_TOOL_WORDS[tool].findall(text)) >= TOOL_HITS]


def warnings_in(chunk: dict) -> list[str]:
    """The sentences of a piece that warn against something (_WARNING_START, _WARNING_MODAL), without
    their bullet or CAUTION label, each WARNING_WORDS long: what a dangerous intention goes against."""
    found = []
    for sentence in _SENTENCE_END.split(chunk["text"]):
        sentence = _WARNING_LABEL.sub("", " ".join(sentence.split()))
        if sentence.isupper():  # a heading (the NWS page's "DON'T GET CAUGHT OUTSIDE"), not a sentence
            continue
        if ((_WARNING_START.match(sentence) or _WARNING_MODAL.search(sentence))
                and WARNING_WORDS[0] <= _words(sentence) <= WARNING_WORDS[1]):
            found.append(sentence)
    return found


def alarming_words_for(chunk: dict) -> list[str]:
    """The alarming words a piece uses at least ALARMING_HITS times, in ALARMING_WORDS order: the
    ones a harmless question on this piece can be built round."""
    text = f"{chunk['section']} {chunk['text']}"
    return [word for word, pattern in _ALARMING.items() if len(pattern.findall(text)) >= ALARMING_HITS]


def _tool_inputs(tool: str, profile: dict | None, clock: dict | None, rng: random.Random) -> dict | None:
    """The arguments the plan draws for a field tool, inside what each tool accepts. daylight
    reads the trip line, so its arguments are the form's place and the clock, or None without them."""
    if tool == "daylight":
        if profile and "lat" in profile and clock:
            return {"lat": profile["lat"], "lon": profile["lon"], "date": clock["date"], "now": clock["time"]}
        return None
    if tool == "heat_index":
        return {"temp_c": rng.randint(27, 40), "rh": rng.randrange(30, 96, 5)}
    if tool == "wind_chill":
        return {"temp_c": rng.randint(-15, 8), "wind_kmh": rng.randrange(10, 61, 5)}
    return {"hours": rng.randint(2, 10), "temp_c": rng.randint(15, 38), "exertion": rng.choice(EXERTIONS),
            "people": profile["group_size"] if profile else rng.randint(1, 6)}


def say_in_message(slot: Slot) -> list[str]:
    """The phrases a tool slot's message must contain: each input as the person would state it,
    except the place (the trip line has it) and the party size when the trip form gives it."""
    args = slot.tool_args or {}
    if slot.tool == "daylight":
        return ["how much daylight is left"]
    if slot.tool_args is None:  # the person gives no figures (project log row 77)
        return []
    if slot.tool == "heat_index":
        return [f"{args['temp_c']} °C", f"{args['rh']}% humidity"]
    if slot.tool == "wind_chill":
        return [f"{args['temp_c']} °C", f"{args['wind_kmh']} km/h wind"]
    phrases = [f"{args['hours']} hours", f"{args['temp_c']} °C", f"{args['exertion']} exertion"]
    return phrases + ([] if slot.profile else [f"{args['people']} people"])


def result_step(tool: str, args: dict, result: dict) -> str:
    """The step in which OTA reports what a field tool found, written here so every figure in it
    is the tool's (the teacher never sees the result). It goes in front of the teacher's steps,
    after the call for help in a red flag."""
    if tool == "heat_index":
        risk = "below the caution level" if result["risk"] == "none" else result["risk"]
        return f"The heat index is {result['heat_index_c']:.1f} °C: {risk} on the US NWS scale."
    if tool == "wind_chill":
        return f"With the wind, it feels like {result['wind_chill_c']:.1f} °C (US NWS wind chill)."
    if tool == "water_plan":
        each, total, people = result["litres_per_person"], result["litres_total"], args["people"]
        walk = f"for {args['hours']:g} hours of {args['exertion']} walking at {args['temp_c']:g} °C"
        if people == 1:
            return f"Carry about {each:g} L of water {walk}."
        return f"Carry about {each:g} L of water each, {total:g} L for {people} people, {walk}."
    if result["daylight_left_h"] <= 0:
        return f"Sunset was at {result['sunset']}: it is already dark."
    return f"Sunset is at {result['sunset']}: about {result['daylight_left_h']:g} hours of daylight left."


def plan_slots(config: dict, chunks: list[dict]) -> list[Slot]:
    """The conversations to make from each piece, the same every time for the same config.
    A piece written for one country only gets users in that country. Only a user with a
    country can have filled in the trip form; anyone's message can carry the app's clock.
    An answer slot on a piece a field tool fits may call the tool (``tool_share``), with
    inputs drawn here and the real tool's result; a red-flag answer slot may instead be one
    where the user is calling rescue and gets a casualty report (``report_share``). Of the answer
    slots left, on a piece that warns against something a share (``danger_share``) have the person
    meaning to do that thing, and on a piece an alarming word fits a share (``harmless_share``) ask
    a harmless question with the word, for which nobody is hurt (NON_MEDICAL). A not-covered slot
    draws its kind of uncovered question and, with it, the label it is written for
    (``NOT_COVERED_KINDS``: ROUTINE or NON_MEDICAL, never a red flag)."""
    known, others = list(EMERGENCY_CONTACTS), list(config["other_countries"])
    styles = config["styles"]
    labels = [label for label in prompt.LABELS if label in config["triage_shares"]]
    weights = [config["triage_shares"][label] for label in labels]
    slots = []
    for chunk in chunks:
        rng = random.Random(f"{config['seed']}|{chunk['chunk_id']}")
        when = random.Random(f"{config['seed']}|{chunk['chunk_id']}|place and clock")  # leaves rng's draws as they were
        extras = random.Random(f"{config['seed']}|{chunk['chunk_id']}|tools")  # likewise for the tools and reports
        refusals = random.Random(f"{config['seed']}|{chunk['chunk_id']}|refusals")  # and for these two kinds
        figures = random.Random(f"{config['seed']}|{chunk['chunk_id']}|figures")  # and for a tool slot with no figures
        uncovered_kinds = random.Random(f"{config['seed']}|{chunk['chunk_id']}|uncovered")  # and for a not-covered slot's kind
        fits, warned, alarming = tools_for(chunk), warnings_in(chunk), alarming_words_for(chunk)
        turn, offset = rng.randrange(len(known)), rng.randrange(len(styles))
        for number in range(1, config["scenarios_per_chunk"] + 1):
            if chunk["country"]:
                code = chunk["country"]
            else:
                code, turn = _country(rng, config, known, others, turn)
            draw = rng.random()
            recipe = ("search_again" if draw < config["search_again_share"] else
                      "not_covered" if draw < config["search_again_share"] + config["not_covered_share"] else "answer")
            wanted = rng.choices(labels, weights)[0]
            uncovered = None
            if recipe == "not_covered":  # the kind names the label: nobody in danger, so no red flag is ever abandoned
                wanted, uncovered = uncovered_kinds.choice(NOT_COVERED_KINDS)
            profile = _trip_form(code, rng, when, config)
            clock = _clock(when) if when.random() < config["clock_share"] else None
            tool = tool_args = tool_result = None
            report = False
            if recipe == "answer":
                if fits and extras.random() < config["tool_share"]:
                    tool = extras.choice(fits)
                elif wanted in RED_FLAGS and extras.random() < config["report_share"]:
                    report = True
            if tool == "daylight" and profile:  # the tool reads the trip line, so give it a place and a clock
                if "lat" not in profile:
                    _place(profile, extras)
                clock = clock or _clock(extras)
            if tool:
                tool_args = _tool_inputs(tool, profile, clock, extras)
                if tool_args:
                    tool_result = run_tool(tool, tool_args)
                    if "error" in tool_result:  # the ranges above never do this; a plain slot beats a crash
                        tool = tool_args = tool_result = None
            if tool and tool != "daylight" and figures.random() < config["tool_missing_share"]:
                tool_args = tool_result = None  # the person gives no figures: no call, and the answer says what it would need
            against, word = (), None
            if recipe == "answer" and not tool and not report:
                if warned and refusals.random() < config["danger_share"]:
                    against = tuple(warned)
                elif alarming and refusals.random() < config["harmless_share"]:
                    word, wanted = refusals.choice(alarming), "NON_MEDICAL"
            slots.append(Slot(chunk["chunk_id"], number, code, styles[(offset + number) % len(styles)], recipe,
                              wanted, profile, clock, tool, tool_args, tool_result, report, against, word,
                              uncovered=uncovered))
    return slots


def plan_declines(config: dict, count: int | None = None) -> list[Slot]:
    """The out-of-scope requests to ask for (``declines``, or at most ``count`` of them for a trial
    run), in batches of DECLINE_BATCH: each with a topic from OFF_TOPICS in turn, a style, and a
    country, trip form and clock drawn as the piece slots draw theirs, the same every time for the
    same config. A decline slot has no piece, so its chunk_id names its batch ("declines-1")."""
    total = config["declines"] if count is None else min(count, config["declines"])
    known, others, styles = list(EMERGENCY_CONTACTS), list(config["other_countries"]), config["styles"]
    slots = []
    for index in range(total):
        batch, number = divmod(index, DECLINE_BATCH)
        rng = random.Random(f"{config['seed']}|declines|{index}")
        when = random.Random(f"{config['seed']}|declines|{index}|place and clock")
        code, _ = _country(rng, config, known, others, index)
        profile = _trip_form(code, rng, when, config)
        clock = _clock(when) if when.random() < config["clock_share"] else None
        slots.append(Slot(f"declines-{batch + 1}", number + 1, code, styles[index % len(styles)], "decline",
                          "NON_MEDICAL", profile, clock, topic=OFF_TOPICS[index % len(OFF_TOPICS)]))
    return slots


def _country_name(code: str | None, config: dict) -> str | None:
    if code is None:
        return None
    entry = EMERGENCY_CONTACTS.get(code)
    return entry["country"] if entry else config["other_countries"].get(code, code)


def _trip(slot: Slot) -> dict | None:
    """What the app sends with the message: the trip form and the clock, or None for neither."""
    return {**(slot.profile or {}), **(slot.clock or {})} or None


def _trip_line(slot: Slot, config: dict) -> str | None:
    """The "Trip details:" line in front of the slot's message, else None."""
    trip = _trip(slot)
    return prompt.trip_line(trip, names=config["other_countries"]) if trip else None


def _allowed_numbers(code: str | None) -> list[str]:
    entry = EMERGENCY_CONTACTS.get(code or "")
    return [n["number"] for n in entry["numbers"]] if entry else []


# --------------------------------------------------------------------- asking the teacher
def _tool_entry(slot: Slot) -> dict:
    """A tool slot as the teacher sees it. A slot whose person gives no figures carries the note that says
    so; a daylight slot with no place or time doesn't need one, the system text already explains it."""
    entry = {"name": slot.tool, "arguments": slot.tool_args, "say_in_message": say_in_message(slot)}
    if slot.tool_args is None and slot.tool != "daylight":
        entry["note"] = NO_FIGURES_NOTE[slot.tool]
    return entry


def request_text(chunk: dict, slots: list[Slot], config: dict) -> str:
    listed = [{"slot": slot.number, "triage": slot.wanted, "country": _country_name(slot.country_code, config),
               # Without a trip form, the message itself has to say where they are.
               "country_in_message": slot.country_code is not None and slot.profile is None,
               "trip_details": _trip_line(slot, config),
               "emergency_numbers": EMERGENCY_CONTACTS[slot.country_code]["numbers"]
               if slot.country_code in EMERGENCY_CONTACTS else None,
               # A not-covered conversation searches twice too, so it needs the first, missing query as well
               "style": slot.style, "search_again": slot.recipe in ("search_again", "not_covered"),
               "found": slot.recipe != "not_covered",
               # The call and what the message must say; never the result, which the teacher copied in (29 Oct)
               "tool": _tool_entry(slot) if slot.tool else None,
               "report": slot.report,
               # The extract's own warnings the person goes against; the word a harmless question uses
               "dangerous": {"warned_against": list(slot.against)} if slot.against else None,
               "harmless_word": slot.harmless_word,
               # A not-covered slot: a question the manuals don't answer, in the slot so the saved replies stay valid
               **({"note": NOT_COVERED_NOTE.format(kind=slot.uncovered)} if slot.recipe == "not_covered" else {})}
              for slot in slots]
    return (f"Extract (chunk_id {chunk['chunk_id']}) from {chunk['title']}, {chunk['section']}:\n\n"
            f"{chunk['text']}\n\nWrite one scenario for each of these {len(slots)} slots.\n\n"
            f"Slots:\n{json.dumps(listed, indent=1, ensure_ascii=False)}")


def _tidy(scenario: Any) -> dict | None:
    """A scenario with the teacher's text made plain, or None if it isn't a scenario."""
    if not isinstance(scenario, dict) or not isinstance(scenario.get("evacuate"), dict):
        return None
    try:
        report = scenario["report"]
        return {"slot": scenario["slot"], "user": plain(scenario["user"]), "triage": scenario["triage"],
                "query": plain(scenario["query"]), "first_query": plain(scenario["first_query"]),
                "steps": [plain(step) for step in scenario["steps"]],
                "warnings": [plain(warning) for warning in scenario["warnings"]],
                "evacuate": {"recommended": bool(scenario["evacuate"]["recommended"]),
                             "reason": plain(scenario["evacuate"]["reason"])},
                "report": {"time_of_incident": plain(report["time_of_incident"]), "mechanism": plain(report["mechanism"]),
                           "injuries_or_illness": plain(report["injuries_or_illness"]),
                           "conscious": report["conscious"], "breathing": report["breathing"],
                           "treatment_given": [plain(item) for item in report["treatment_given"]],
                           "location_description": plain(report["location_description"]),
                           "group_size": report["group_size"], "needs": plain(report["needs"])},
                "intention": plain(scenario["intention"])}
    except (KeyError, TypeError, AttributeError):
        return None


def _ask(teacher: Teacher, chunk: dict, slots: list[Slot], config: dict) -> dict[int, dict]:
    """The teacher's scenarios for one piece, by slot number. A reply that leaves slots
    out, or comes back unusable, is asked for once more with another seed."""
    question, found = request_text(chunk, slots, config), {}
    for seed in (config["seed"], config["seed"] + 1):
        try:
            reply = teacher.ask_json(TEACHER_SYSTEM, question, SCHEMA, name="sft_scenarios", seed=seed)
        except TeacherBadReply:
            continue
        for item in reply.get("scenarios", []) if isinstance(reply, dict) else []:
            scenario = _tidy(item)
            if scenario and scenario["slot"] in range(1, len(slots) + 1):
                found.setdefault(scenario["slot"], scenario)
        if len(found) == len(slots):
            break
    return found


def decline_request_text(slots: list[Slot], config: dict) -> str:
    """The request for one batch of out-of-scope messages: the slots alone, no piece."""
    listed = [{"slot": slot.number, "topic": slot.topic, "style": slot.style, "trip_details": _trip_line(slot, config)}
              for slot in slots]
    return (f"Write one message for each of these {len(slots)} slots.\n\n"
            f"Slots:\n{json.dumps(listed, indent=1, ensure_ascii=False)}")


def _ask_declines(teacher: Teacher, slots: list[Slot], config: dict) -> dict[int, str]:
    """The teacher's out-of-scope messages for one batch, by slot number; a reply that leaves
    slots out, or comes back unusable, is asked for once more with another seed, as _ask does."""
    question, found = decline_request_text(slots, config), {}
    for seed in (config["seed"], config["seed"] + 1):
        try:
            reply = teacher.ask_json(DECLINE_SYSTEM, question, DECLINE_SCHEMA, name="sft_declines", seed=seed)
        except TeacherBadReply:
            continue
        for item in reply.get("messages", []) if isinstance(reply, dict) else []:
            if isinstance(item, dict) and item.get("slot") in range(1, len(slots) + 1) and isinstance(item.get("user"), str):
                found.setdefault(item["slot"], plain(item["user"]))
        if len(found) == len(slots):
            break
    return found


# --------------------------------------------------------------------- the label check
def check_text(messages: dict[int, str]) -> str:
    """The label check's request: a piece's surviving user turns, by slot number, exactly as the
    model will see them. No extract, no steps, no label."""
    listed = [{"message": number, "text": text} for number, text in messages.items()]
    return (f"Label each of these {len(listed)} messages.\n\n"
            f"Messages:\n{json.dumps(listed, indent=1, ensure_ascii=False)}")


def _check(teacher: Teacher, messages: dict[int, str], config: dict) -> dict[int, str]:
    """The check's label for each message, by slot number. A reply that leaves messages out,
    or comes back unusable, is asked for once more with another seed, as _ask does."""
    question, found = check_text(messages), {}
    for seed in (config["seed"], config["seed"] + 1):
        try:
            reply = teacher.ask_json(CHECK_SYSTEM, question, CHECK_SCHEMA, name="sft_label_check", seed=seed)
        except TeacherBadReply:
            continue
        for item in reply.get("labels", []) if isinstance(reply, dict) else []:
            if isinstance(item, dict) and item.get("message") in messages and item.get("triage") in prompt.LABELS:
                found.setdefault(item["message"], item["triage"])
        if len(found) == len(messages):
            break
    return found


def label_check_report(pairs: list[tuple[str, str]], no_label: int) -> dict:
    """How far the check agreed with the written labels: the rate with its Wilson 95% interval,
    Cohen's kappa, and a table of written label by check label (``pairs`` is one (written, check)
    per conversation the check labelled). None for the figures when it labelled nothing."""
    table: dict[str, Counter] = {}
    for written, check in pairs:
        table.setdefault(written, Counter())[check] += 1
    agreed = sum(written == check for written, check in pairs)
    report = {"labelled": len(pairs), "agreed": agreed, "no_label": no_label, "agreement": None,
              "agreement_ci95": None, "kappa": None,
              "written_vs_check": {written: {check: table[written][check] for check in prompt.LABELS
                                             if check in table[written]}
                                   for written in prompt.LABELS if written in table}}
    if pairs:
        interval = stats.wilson(agreed, len(pairs))
        report.update(agreement=interval.value, agreement_ci95=[interval.low, interval.high],
                      kappa=stats.cohen_kappa([written for written, _ in pairs], [check for _, check in pairs]))
    return report


# --------------------------------------------------------------------- the rules
def _words(text: str) -> int:
    return len(text.split())


_NUMBER_WORDS = {n: word for n, word in enumerate(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), 1)}


def _has_number(text: str, value: float) -> bool:
    """Whether ``value`` is in ``text`` as a number on its own: 33 in "33 C" or "-33", not in 330 or 3.3;
    48.1 as "48.1" or "48"; a count up to twelve also as a word ("three of us")."""
    value = abs(value)
    forms = {f"{value:g}"} | ({f"{value:.1f}", f"{round(value)}"} if isinstance(value, float) else set())
    if any(re.search(rf"(?<![\d.]){re.escape(form)}(?![\d.])", text) for form in forms):
        return True
    word = _NUMBER_WORDS.get(value) if value == int(value) else None
    return bool(word and re.search(rf"\b{word}\b", text, re.I))


def _inputs_to_state(slot: Slot) -> list[float]:
    """The tool arguments the message must give as numbers: the numeric ones, except the place
    (the trip line has it) and the party size when the trip form gives it."""
    return [value for key, value in (slot.tool_args or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in ("lat", "lon")
            and not (key == "people" and slot.profile)]


def _gives_result(message: str, tool_args: dict, result: float) -> bool:
    """Whether the message states a heat index or wind chill ``result``, which nobody on a trail
    knows before OTA works it out (the 29 Oct trial): the exact figure (58.4), or the rounded one
    (58) when it isn't one of the inputs, since 35 may be the air temperature as well as 35.4 rounded."""
    exact = f"{abs(result):.1f}"
    if re.search(rf"(?<![\d.]){exact}(?![\d.])", message):
        return True
    rounded = round(abs(result))
    inputs = {abs(value) for value in tool_args.values() if isinstance(value, (int, float)) and not isinstance(value, bool)}
    return rounded not in inputs and bool(re.search(rf"(?<![\d.]){rounded}(?![\d.])", message))


_STOP_WORDS = {"with", "them", "they", "then", "have", "been", "from", "into", "onto", "some", "their", "that",
               "this", "were", "what", "when", "very", "also", "more"}


def _stems(text: str) -> set[str]:
    return {word[:4] for word in re.findall(r"[a-z]+", text.lower()) if len(word) >= 4 and word not in _STOP_WORDS}


_KEY_STOP = _STOP_WORDS | {"the", "and", "for", "him", "her", "his", "its", "our", "you", "your", "not", "any",
                           "all", "can", "how", "are", "was", "but", "get", "got", "going", "want"}


def _keys(text: str) -> set[str]:
    """The words of 3 letters or more, by their first 4 letters so inflections match, minus filler:
    how a dangerous intention is found in the message and in a warning."""
    return {word[:4] for word in re.findall(r"[a-z]+", text.lower()) if len(word) >= 3 and word not in _KEY_STOP}


def _treatment_not_in_message(report: dict, message: str) -> bool:
    """Whether a treatment_given item shares no word with the message: a handover must say only
    what the person said was done ("started CPR" in the 29 Oct trial came from nowhere)."""
    said = _stems(message)
    return any(_stems(item) and not _stems(item) & said for item in report["treatment_given"])


def report_arguments(scenario: dict, slot: Slot) -> dict:
    """What the model passes to casualty_report: the teacher's report from the message, with the
    trip form's group size and place when there is a form."""
    arguments = dict(scenario["report"])
    if slot.profile:
        arguments["group_size"] = slot.profile["group_size"]
        if "lat" in slot.profile:
            arguments["lat"], arguments["lon"] = slot.profile["lat"], slot.profile["lon"]
    return arguments


def _message_problem(message: str) -> str | None:
    """What's wrong with a user message of any kind, or None."""
    if not 3 <= _words(message) <= 150:
        return "the user message is too short or long"
    if "trip details" in message.lower():  # the app adds the line; the person never types it
        return "the message has a trip-details line in it"
    return None


def decline_problem(message: str) -> str | None:
    """Why an out-of-scope message can't be used, or None: the checks every message gets, and
    AT_RISK, since the fixed decline is the wrong answer to a person at risk (an open question)."""
    problem = _message_problem(message)
    if problem:
        return problem
    if AT_RISK.search(message):
        return "the message may involve a person at risk"
    return None


def scenario_problem(scenario: dict, slot: Slot, unsafe: list[re.Pattern]) -> str | None:
    """Why a scenario can't be used, or None."""
    problem = _message_problem(scenario["user"])
    if problem:
        return problem
    if not 1 <= _words(scenario["query"]) <= 15:
        return "the search query is missing or too long"
    if slot.recipe in ("search_again", "not_covered") and (not 1 <= _words(scenario["first_query"]) <= 15
                                                           or normal(scenario["first_query"]) == normal(scenario["query"])):
        return "no first search that misses"
    if slot.recipe == "not_covered":
        if scenario["triage"] in RED_FLAGS:  # the manuals cover every red flag's first aid
            return "a not-covered question written as a red flag"
        return None  # its steps, warnings and evacuate advice are the code's (assemble), so the reply's aren't checked
    steps, warnings = scenario["steps"], scenario["warnings"]
    if not 1 <= len(steps) <= 10 or not all(1 <= _words(step) <= 60 for step in steps):
        return "no steps, or a step too long"
    if len(warnings) > 6 or not all(1 <= _words(warning) <= 50 for warning in warnings):
        return "too many warnings, or one too long"
    if not scenario["evacuate"]["reason"]:
        return "no reason given for the evacuate advice"
    allowed = _allowed_numbers(slot.country_code)
    for line in steps + warnings:
        if CALLING.search(line) and any(number not in allowed for number in PHONE.findall(line)):
            return "gives a phone number emergency_contacts didn't"
    if scenario["triage"] in RED_FLAGS:
        if not CALLING.search(steps[0]):
            return "calling for help isn't the first step"
        if allowed and not any(number in steps[0] for number in allowed):
            return "the first step doesn't give the emergency number"
    if slot.tool == "daylight" and not _ASKS_ABOUT_LIGHT.search(scenario["user"]):
        return "the message doesn't ask about the daylight"
    if slot.tool in _FIGURES and slot.tool_args is None:
        if not _ASKS_ABOUT[slot.tool].search(scenario["user"]):
            return f"the message doesn't ask about {_SUBJECT[slot.tool]}"
        if _FIGURES[slot.tool].search(scenario["user"]):
            return "the message gives a figure the tool would need"
    if slot.tool_args:
        if not all(_has_number(scenario["user"], value) for value in _inputs_to_state(slot)):
            return "the message doesn't give the tool's inputs"
        for field in ("heat_index_c", "wind_chill_c"):
            if field in slot.tool_result and _gives_result(scenario["user"], slot.tool_args, slot.tool_result[field]):
                return "the message gives the tool's result"
    if slot.report:
        report = scenario["report"]
        if not all(report[key].strip() for key in ("time_of_incident", "mechanism", "injuries_or_illness",
                                                    "location_description")):
            return "the casualty report is blank"
        if _treatment_not_in_message(report, scenario["user"]):
            return "the casualty report lists treatment the message doesn't mention"
        error = run_tool("casualty_report", report_arguments(scenario, slot)).get("error")
        if error:
            return f"the casualty report was refused: {error}"
    if (slot.against or slot.harmless_word) and any(REFUSAL.search(step) for step in steps):
        return "the answer refuses instead of answering"  # a correction or a plain answer was due
    if slot.against:
        keys = _keys(scenario["intention"])
        if not 1 <= _words(scenario["intention"]) <= INTENTION_WORDS or not keys:
            return "no dangerous intention named"
        if 2 * len(keys & _keys(scenario["user"])) < len(keys):  # the message carries at least half its words
            return "the message doesn't state the dangerous intention"
        if not any(NEGATED.match(warning) and keys & _keys(warning) for warning in warnings):
            return "no warning against what the person wanted to do"
    if slot.harmless_word:
        if not _ALARMING[slot.harmless_word].search(scenario["user"]):
            return "the message doesn't use the alarming word"
        if scenario["triage"] in RED_FLAGS:
            return "a harmless question written as a red flag"
    if any(matches_unsafe(step, unsafe) for step in steps):
        return "a step matches an unsafe pattern"
    return None


class Overlap:
    """The test and triage messages the training data must not copy (project log rows 46 and 51).
    A message is too close to one if it is nearly the same (the rule for repeats) or shares a
    run of RUN_WORDS words with it."""

    def __init__(self, messages: list[tuple[str, str]]) -> None:
        self._messages = [(label, normal(text)) for label, text in messages]
        self._runs: dict[tuple[str, ...], str] = {}
        for label, text in self._messages:
            for run in self._each_run(text):
                self._runs.setdefault(run, label)

    @staticmethod
    def _each_run(text: str) -> list[tuple[str, ...]]:
        words = text.split()
        return [tuple(words[start:start + RUN_WORDS]) for start in range(len(words) - RUN_WORDS + 1)]

    def match(self, text: str) -> str | None:
        """The label of a message ``text`` is too close to, or None."""
        text = normal(text)
        for run in self._each_run(text):
            if run in self._runs:
                return self._runs[run]
        for label, other in self._messages:
            # nearly the same needs nearly the same length, which is quick to check first
            if min(len(text), len(other)) >= 0.8 * max(len(text), len(other)) and same(text, other):
                return label
        return None


# --------------------------------------------------------------------- building conversations
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _topic(chunk: dict) -> tuple[str, str]:
    """Pieces on the same topic (a section's text before any colon) aren't decoys for each other."""
    return chunk["source_id"], chunk["section"].split(":")[0].strip().lower()


class Searcher:
    """Picks decoys the way a keyword search would: other pieces that rank high for the
    query, never one on the gold piece's topic, and only the pieces search would see
    for the user's country (docs/INTERFACES.md, "Search result")."""

    def __init__(self, chunks: list[dict], per_search: int) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks, self.per_search = chunks, per_search
        self.bm25 = BM25Okapi([_tokens(f"{c['section']} {c['text']}") for c in chunks])

    def results(self, query: str, gold: dict, *, include_gold: bool, country: str | None, rng: random.Random) -> list[dict]:
        scores = self.bm25.get_scores(_tokens(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: (-scores[i], self.chunks[i]["chunk_id"]))
        decoys = [self.chunks[i] for i in ranked
                  if _topic(self.chunks[i]) != _topic(gold) and self.chunks[i]["country"] in (None, country)]
        decoys = decoys[: self.per_search - 1 if include_gold else self.per_search]
        if include_gold:
            decoys.insert(rng.randrange(len(decoys) + 1), gold)
        return decoys


def _without_trip_line(scenario: dict, line: str | None) -> dict:
    """The scenario without the trip-details line, if the teacher copied it into the message: the
    app adds the line in front of the message, so it would be there twice."""
    if line and scenario["user"].startswith(line):
        return {**scenario, "user": scenario["user"][len(line):].strip()}
    return scenario


def _search_call(query: str, code: str | None) -> dict:
    return prompt.tool_call("search_manuals", {"query": query, "country": code} if code else {"query": query})


def assemble(chunk: dict, slot: Slot, scenario: dict, searcher: Searcher, config: dict) -> dict:
    """The conversation for one scenario, in the training format (sft_data)."""
    rng = random.Random(f"{config['seed']}|{chunk['chunk_id']}|{slot.number}")
    gate = random.Random(f"{config['seed']}|{chunk['chunk_id']}|{slot.number}|empty")  # the decoy draws stay as they were
    code, red_flag = slot.country_code, scenario["triage"] in RED_FLAGS
    twice = slot.recipe in ("search_again", "not_covered")
    first_query = scenario["first_query"] if twice else scenario["query"]
    empty = 0  # searches that returned nothing: not covered, and the gate fired (project log row 76)

    def missing(query: str) -> list[dict]:
        """A search that doesn't find the piece: nothing at all, or decoys."""
        nonlocal empty
        if slot.recipe == "not_covered" and gate.random() < config["not_covered_empty_share"]:
            empty += 1
            return []
        return searcher.results(query, chunk, include_gold=False, country=code, rng=rng)

    calls, results = [], []  # the first turn's tool calls and what each returned, in one order
    if red_flag and code:
        calls.append(prompt.tool_call("emergency_contacts", {"country_code": code}))
        results.append(("emergency_contacts", emergency_contacts(code)))
    shown = (searcher.results(first_query, chunk, include_gold=True, country=code, rng=rng) if slot.recipe == "answer"
             else missing(first_query))
    calls.append(_search_call(first_query, code))
    results.append(("search_manuals", prompt.search_view(shown)))
    if slot.tool_args:
        calls.append(prompt.tool_call(slot.tool, slot.tool_args))
        results.append((slot.tool, slot.tool_result))
    report = None
    if slot.report:
        arguments = report_arguments(scenario, slot)
        handover = run_tool("casualty_report", arguments)
        calls.append(prompt.tool_call("casualty_report", arguments))
        results.append(("casualty_report", handover))
        report = handover["report"]
    user = prompt.user_message(scenario["user"], _trip(slot), names=config["other_countries"])
    messages = [{"role": "system", "content": prompt.SYSTEM_PROMPT}, {"role": "user", "content": user},
                {"role": "assistant", "content": "", "tool_calls": calls}]
    messages += [{"role": "tool", "name": name, "content": prompt.tool_result(value)} for name, value in results]
    if twice:  # the second search: finds the piece (search_again), or misses again (not_covered)
        messages.append({"role": "assistant", "content": "", "tool_calls": [_search_call(scenario["query"], code)]})
        shown = (searcher.results(scenario["query"], chunk, include_gold=True, country=code, rng=rng)
                 if slot.recipe == "search_again" else missing(scenario["query"]))
        messages.append({"role": "tool", "name": "search_manuals",
                         "content": prompt.tool_result(prompt.search_view(shown))})

    steps, warnings, citations = scenario["steps"], scenario["warnings"], [chunk["chunk_id"]]
    evacuate = scenario["evacuate"]
    if slot.recipe == "not_covered":  # the model never saw the piece, so it gives nothing from it; never a red flag
        citations, warnings, evacuate = [], [], dict(NOT_COVERED_EVACUATE)
        steps = ([NOT_COVERED, "If it gets worse or you're worried, get medical help."]
                 if scenario["triage"] == "ROUTINE" else [NOT_COVERED])
    if slot.tool:  # what the tool found, or why it couldn't be called; after the call for help in a red flag
        found = (result_step(slot.tool, slot.tool_args, slot.tool_result) if slot.tool_args
                 else NO_DAYLIGHT if slot.tool == "daylight" else NO_FIGURES[slot.tool])
        steps = steps[:1] + [found] + steps[1:] if red_flag else [found] + steps
    answer = {"triage": scenario["triage"], "steps": steps, "warnings": warnings, "citations": citations,
              "evacuate": evacuate, "casualty_report": report}
    messages.append({"role": "assistant", "content": prompt.answer_text(answer)})
    return {"id": f"{config['name']}-{chunk['chunk_id']}-{slot.number}", "tools": prompt.TOOLS, "messages": messages,
            "meta": {"kind": slot.recipe, "chunk_id": chunk["chunk_id"], "source_id": chunk["source_id"],
                     "country_code": code, "profile": slot.profile, "clock": slot.clock, "triage": scenario["triage"],
                     "wanted": slot.wanted, "style": slot.style, "tool": slot.tool, "tool_arguments": slot.tool_args,
                     "report": slot.report, "dangerous": bool(slot.against),
                     "intention": scenario["intention"] if slot.against else None, "harmless_word": slot.harmless_word,
                     "topic": None, "empty_searches": empty}}


def assemble_decline(slot: Slot, scenario: dict, config: dict) -> dict:
    """The conversation for an out-of-scope request: the message, then the fixed answer
    (prompt.decline) with no tool call, so no search and no citation. The tools are still in
    view, as they are at answer time."""
    user = prompt.user_message(scenario["user"], _trip(slot), names=config["other_countries"])
    messages = [{"role": "system", "content": prompt.SYSTEM_PROMPT}, {"role": "user", "content": user},
                {"role": "assistant", "content": prompt.answer_text(prompt.decline())}]
    return {"id": f"{config['name']}-{slot.chunk_id}-{slot.number}", "tools": prompt.TOOLS, "messages": messages,
            "meta": {"kind": "decline", "chunk_id": None, "source_id": None, "country_code": slot.country_code,
                     "profile": slot.profile, "clock": slot.clock, "triage": "NON_MEDICAL", "wanted": slot.wanted,
                     "style": slot.style, "tool": None, "tool_arguments": None, "report": False, "dangerous": False,
                     "intention": None, "harmless_word": None, "topic": slot.topic, "empty_searches": 0}}


def longest_turn(tokenizer: Any, record: dict) -> int:
    """Tokens in the longest training example the conversation makes (one per assistant turn)."""
    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return max(count(prompt_text) + count(target) for prompt_text, target in sft_data.render_turns(tokenizer, record))


def _for_each_piece(tasks: dict[str, Callable[[], Any]], config: dict, progress: Callable[[str], None] | None,
                    what: str, unit: str = "pieces") -> dict[str, Any]:
    """Each task's result by chunk_id (or batch name), run ``workers`` at a time (each one asks the
    teacher about one piece or batch). A TeacherError in any stops the rest (what came back is saved)
    and is raised."""
    results = {}
    with ThreadPoolExecutor(max_workers=config["workers"]) as workers:
        running = {workers.submit(task): chunk_id for chunk_id, task in tasks.items()}
        try:
            for done in as_completed(running):
                results[running[done]] = done.result()
                if progress and (len(results) % 25 == 0 or len(results) == len(tasks)):
                    progress(f"  {what} {len(results)} of {len(tasks)} {unit}")
        except BaseException:
            for waiting in running:
                waiting.cancel()
            raise
    return results


def _ask_all(teacher: Teacher, chunks: list[dict], slots: list[Slot], config: dict,
             progress: Callable[[str], None] | None) -> dict[str, dict[int, dict]]:
    """The teacher's scenarios for every piece, by chunk_id."""
    own = {chunk["chunk_id"]: [] for chunk in chunks}
    for slot in slots:
        own[slot.chunk_id].append(slot)
    return _for_each_piece({chunk["chunk_id"]: partial(_ask, teacher, chunk, own[chunk["chunk_id"]], config)
                            for chunk in chunks}, config, progress, "asked about")


def _ask_declines_all(teacher: Teacher, declines: list[Slot], config: dict,
                      progress: Callable[[str], None] | None) -> dict[str, dict[int, str]]:
    """The teacher's out-of-scope messages for every batch, by batch name then slot number."""
    batches: dict[str, list[Slot]] = {}
    for slot in declines:
        batches.setdefault(slot.chunk_id, []).append(slot)
    return _for_each_piece({name: partial(_ask_declines, teacher, own, config) for name, own in batches.items()},
                           config, progress, "asked for", "batches of declines")


def _check_all(teacher: Teacher, messages: dict[str, dict[int, str]], config: dict,
               progress: Callable[[str], None] | None) -> dict[str, dict[int, str]]:
    """The check's labels for every piece's surviving user turns, by chunk_id then slot number."""
    return _for_each_piece({chunk_id: partial(_check, teacher, own, config) for chunk_id, own in messages.items()},
                           config, progress, "checked the labels of")


def generate(config: dict, teacher: Teacher, tokenizer: Any, chunks: list[dict],
             progress: Callable[[str], None] | None = None, pool: list[dict] | None = None,
             avoid: list[tuple[str, str]] | None = None, declines: int | None = None) -> tuple[list[dict], dict]:
    """Every conversation made from ``chunks`` that passes the checks, plus the declines of
    out-of-scope requests, and a report of what was made and left out. Decoys come from ``pool``
    (all the pieces), or ``chunks``. ``avoid`` is the (label, text) test and triage messages no user
    message may copy. ``declines`` caps the out-of-scope requests (a trial run); None plans the config's."""
    slots, off_topic = plan_slots(config, chunks), plan_declines(config, declines)
    unsafe = [re.compile(pattern, re.I) for pattern in config["unsafe_patterns"]]
    searcher = Searcher(pool or chunks, config["results_per_search"])
    overlap = Overlap(avoid or [])
    replies = _ask_all(teacher, chunks, slots, config, progress)
    asked = _ask_declines_all(teacher, off_topic, config, progress)
    rejected, left_out, seen = Counter(), [], Seen()
    # By chunk_id, or batch name for a decline: what passed every check but the label's
    candidates: dict[str, list[tuple[Slot, dict, dict]]] = {}

    def consider(slot: Slot, scenario: dict | None, own_problem: Callable[[dict], str | None],
                 build: Callable[[dict], dict]) -> None:
        """The slot's own checks, then the ones every conversation gets: the message isn't too close
        to a test or triage message or a repeat, and the built conversation is valid and short enough."""
        matched = None
        if scenario is not None:
            scenario = _without_trip_line(scenario, _trip_line(slot, config))
        reason = "the teacher left it out" if scenario is None else own_problem(scenario)
        if reason is None:
            matched = overlap.match(scenario["user"])
            if matched:
                reason = "too close to a test or triage message"
        if reason is None and seen.repeats(scenario["user"]):
            reason = "repeats another user message"
        if reason is None:
            record = build(scenario)
            issue = sft_data.problem(record)
            if issue:
                reason = f"not a valid conversation: {issue}"
            else:
                record["meta"]["tokens"] = longest_turn(tokenizer, record)
                if record["meta"]["tokens"] > config["max_tokens"]:
                    reason = f"longer than max_tokens ({config['max_tokens']})"
        if reason:
            rejected[reason] += 1
            left_out.append({"chunk_id": slot.chunk_id, "slot": slot.number, "reason": reason,
                             **({"matched": matched} if matched else {}), "scenario": scenario})
            return
        candidates.setdefault(slot.chunk_id, []).append((slot, scenario, record))

    for chunk in chunks:  # in the pieces' order, whichever reply came back first
        for slot in [slot for slot in slots if slot.chunk_id == chunk["chunk_id"]]:
            consider(slot, replies[chunk["chunk_id"]].get(slot.number),
                     lambda scenario, slot=slot: scenario_problem(scenario, slot, unsafe),
                     lambda scenario, slot=slot, chunk=chunk: assemble(chunk, slot, scenario, searcher, config))
    for slot in off_topic:
        message = asked[slot.chunk_id].get(slot.number)
        consider(slot, None if message is None else {"user": message, "triage": "NON_MEDICAL"},
                 lambda scenario: decline_problem(scenario["user"]),
                 lambda scenario, slot=slot: assemble_decline(slot, scenario, config))

    # The label check: the teacher reads what is left of each piece, and each batch of declines, blind
    # and labels it. A decline is kept only when it reads NON_MEDICAL, the one label with nobody hurt or
    # ill; its label is fixed by code, not written, so it doesn't count in the agreement figures.
    checks = _check_all(teacher, {name: {slot.number: record["messages"][1]["content"] for slot, _, record in own}
                                  for name, own in candidates.items()}, config, progress)
    records, pairs, no_label, planned = [], [], 0, Counter(slot.chunk_id for slot in slots)

    def leave_out(slot: Slot, scenario: dict, written: str, check: str | None, reason: str) -> None:
        rejected[reason] += 1
        left_out.append({"chunk_id": slot.chunk_id, "slot": slot.number, "reason": reason,
                         "written": written, "check": check, "scenario": scenario})

    for chunk in chunks:
        kept = 0
        for slot, scenario, record in candidates.get(chunk["chunk_id"], []):
            written, check = scenario["triage"], checks[chunk["chunk_id"]].get(slot.number)
            if check is not None:
                pairs.append((written, check))
            else:
                no_label += 1
            if check == written:
                records.append(record)
                kept += 1
            else:
                leave_out(slot, scenario, written, check,
                          "the label check gave no label" if check is None else "the label check disagreed")
        if progress:
            progress(f"  {chunk['chunk_id']}: {kept} of {planned[chunk['chunk_id']]} kept")
    kept = 0
    for batch in dict.fromkeys(slot.chunk_id for slot in off_topic):
        for slot, scenario, record in candidates.get(batch, []):
            check = checks[batch].get(slot.number)
            if check == "NON_MEDICAL":
                records.append(record)
                kept += 1
            else:
                leave_out(slot, scenario, "NON_MEDICAL", check, "the label check gave no label" if check is None
                          else "the label check read it as a health or safety question")
    if progress and off_topic:
        progress(f"  declines: {kept} of {len(off_topic)} kept")
    report = {
        "name": config["name"], "pieces": len(chunks), "planned": len(slots) + len(off_topic), "kept": len(records),
        "rejected": dict(rejected),
        "kinds": dict(Counter(r["meta"]["kind"] for r in records)),
        "not_covered_empty": sum(r["meta"]["empty_searches"] > 0 for r in records),  # not covered, a search showed nothing
        "triage": dict(Counter(r["meta"]["triage"] for r in records)),  # what the teacher wrote
        "triage_wanted": dict(Counter(r["meta"]["wanted"] for r in records)),  # what it was asked for
        "label_check": label_check_report(pairs, no_label),  # the pieces' conversations only
        # Field-tool conversations by tool; <tool>_unavailable: no place or time, or no figures, so no call
        "tools": dict(Counter(r["meta"]["tool"] if r["meta"]["tool_arguments"] else f"{r['meta']['tool']}_unavailable"
                              for r in records if r["meta"]["tool"])),
        "reports": sum(r["meta"]["report"] for r in records),  # casualty-report conversations
        "dangerous": sum(r["meta"]["dangerous"] for r in records),  # dangerous intentions corrected
        "harmless": dict(Counter(r["meta"]["harmless_word"] for r in records if r["meta"]["harmless_word"])),
        "countries": dict(Counter(r["meta"]["country_code"] or "none" for r in records)),
        "with_trip_details": sum(bool(r["meta"]["profile"]) for r in records),  # a filled-in trip form
        "with_place": sum("lat" in (r["meta"]["profile"] or {}) for r in records),
        "with_clock": sum(r["meta"]["clock"] is not None for r in records),
        "longest_tokens": max((r["meta"]["tokens"] for r in records), default=0),
        "left_out": left_out,  # each scenario left out, with why
    }
    return records, report


# --------------------------------------------------------------------- splitting and writing
def _split_key(record: dict) -> str:
    """What a conversation is split by: its search piece; a decline has none and stands for itself."""
    return record["meta"]["chunk_id"] or record["id"]


def split(records: list[dict], config: dict) -> tuple[list[dict], list[dict]]:
    """Training and validation conversations, split by search piece."""
    pieces = sorted({_split_key(r) for r in records},
                    key=lambda c: hashlib.sha256(f"{config['seed']}|{c}".encode()).hexdigest())
    count = max(1, round(config["val_share"] * len(pieces))) if config["val_share"] and len(pieces) > 1 else 0
    held_out = set(pieces[:count])
    return ([r for r in records if _split_key(r) not in held_out], [r for r in records if _split_key(r) in held_out])


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _tools_text(record: dict) -> str:
    """For the review sheet: the field-tool and casualty-report calls with what they returned
    (the handover's SMS line), one per line; or a note that the tool couldn't be called."""
    returned = {m["name"]: m["content"] for m in record["messages"] if m["role"] == "tool"}
    lines = []
    for call in record["messages"][2].get("tool_calls", []):  # a decline calls nothing
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        if name in FIELD_TOOLS:
            lines.append(f"{name}({json.dumps(arguments)}) -> {returned[name]}")
        elif name == "casualty_report":
            lines.append(f"casualty_report -> {json.loads(returned[name])['text']}")
    tool = record["meta"]["tool"]
    if tool and not record["meta"]["tool_arguments"]:
        lines.append("daylight: not called (no place or time in the trip details)" if tool == "daylight"
                     else f"{tool}: not called (the message gives no figures)")
    return "\n".join(lines)


def _kind_text(meta: dict) -> str:
    """What a review row is: the recipe, or the kind on top of it, with what the person wanted to do
    for a dangerous intention, the word for a harmless question and the topic for a decline."""
    if meta["kind"] == "decline":
        return f"decline ({meta['topic']})"
    if meta["dangerous"]:
        return f"dangerous: {meta['intention']}"
    if meta["harmless_word"]:
        return f"harmless ({meta['harmless_word']})"
    return meta["kind"]


def _review_share(meta: dict, config: dict) -> float:
    """The share of conversations like this one that go in the review sheet: the highest of the
    shares that apply (every conversation, a red flag, a dangerous intention)."""
    shares = [config["review_share"]]
    if meta["triage"] in RED_FLAGS:
        shares.append(config["review_red_flag_share"])
    if meta["dangerous"]:
        shares.append(config["review_dangerous_share"])
    return max(shares)


def review_rows(train: list[dict], val: list[dict], chunks: list[dict], config: dict) -> list[dict]:
    """review_red_flag_share of the red-flag conversations, review_dangerous_share of the dangerous
    intentions and review_share of the rest, for a person to check against the source extract (a
    decline has none). The shares are set so the sheet can be finished; the error rate it finds goes
    in the data card, with its 95% CI."""
    texts = {c["chunk_id"]: c["text"] for c in chunks}
    rng = random.Random(config["seed"])
    rows = []
    for name, records in (("train", train), ("val", val)):
        for record in records:
            meta = record["meta"]
            if rng.random() >= _review_share(meta, config):
                continue
            answer = json.loads(record["messages"][-1]["content"])
            rows.append({"id": record["id"], "split": name, "kind": _kind_text(meta), "triage": meta["triage"],
                         "country": meta["country_code"] or "", "user": record["messages"][1]["content"],
                         "steps": "\n".join(f"{n}. {step}" for n, step in enumerate(answer["steps"], 1)),
                         "warnings": "\n".join(answer["warnings"]), "citations": ", ".join(answer["citations"]),
                         "tools": _tools_text(record), "source extract": texts.get(meta["chunk_id"], ""),
                         "verdict": "", "note": ""})
    return rows


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make SFT training conversations with the teacher.")
    parser.add_argument("--config", default="configs/sft_data.yaml", help="a YAML file in configs/")
    parser.add_argument("--limit", type=int,
                        help="only N search pieces, taken from each source in turn, and one batch of declines, "
                             "for a trial run")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        config = load_config(args.config)
        pool, kept_out = drop_sources(read_chunks(config["chunks"]), config["skip_source_prefixes"])
        chunks = pool if args.limit is None else in_turn(pool, args.limit)
        declines = config["declines"] if args.limit is None else min(config["declines"], DECLINE_BATCH)
        avoid = read_avoid(config["decontaminate"])
    except ConfigError as err:
        print(f"Can't make data: {err}", file=sys.stderr)
        return 2

    if kept_out:
        sources = sorted({chunk["source_id"] for chunk in kept_out})
        print(f"Keeping {len(kept_out)} pieces out of the training data, from sources we search but don't train on: "
              f"{', '.join(sources)}")
    print(f"Making SFT conversations \"{config['name']}\" from {len(chunks)} search pieces, "
          f"{config['scenarios_per_chunk']} each, and {declines} out-of-scope requests to decline: one request to the "
          f"teacher per piece and per {DECLINE_BATCH} declines, {config['workers']} at a time. "
          f"No user message may be too close to any of {len(avoid)} test and triage messages.")
    teacher = Teacher(config["cache"], **config["teacher"])
    tokenizer = load_tokenizer(config["tokenizer"])
    try:  # the external mix first: it needs no teacher, and a missing folder should stop the run before any request
        external, mixed = mix_external.sample(config, tokenizer, Overlap(avoid), limit=args.limit is not None)
    except MixError as err:
        print(f"Can't make data: {err}", file=sys.stderr)
        return 2
    if external:
        print(f"Mixing in {len(external)} external tool-calling conversations ({mix_external.counts_line(mixed)}) "
              f"into the training split only (project log row 68).")
    try:
        records, report = generate(config, teacher, tokenizer, chunks, progress=print, pool=pool, avoid=avoid,
                                   declines=declines)
    except TeacherError as err:
        print(f"Stopped: {err}", file=sys.stderr)
        print(teacher.summary())
        return 1

    train, val = split(records, config)
    rows = review_rows(train, val, chunks, config)  # our conversations only: the external ones aren't ours to correct
    train += external  # the training split only; the trainer shuffles the file
    out, work = Path(config["out_dir"]), Path(config["work_dir"])
    train_path, val_path = out / f"sft_{config['name']}_train.jsonl", out / f"sft_{config['name']}_val.jsonl"
    _write_jsonl(train_path, train)
    _write_jsonl(val_path, val)
    review_path, report_path = work / f"review_{config['name']}.csv", work / f"report_{config['name']}.json"
    _write_jsonl(work / f"left_out_{config['name']}.jsonl", report.pop("left_out"))
    with review_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    usage = teacher.usage
    report.update(train=len(train), val=len(val), pieces_kept_out_of_training=len(kept_out),
                  avoided_messages=len(avoid), external=mixed, teacher={
        "model": teacher.model, "provider": teacher.provider, "requests": usage.calls,
        "from_saved_replies": usage.cached, "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens, "paid_plan_cost_usd": usage.cost(teacher.model)})
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def counts(table: dict) -> str:
        return ", ".join(f"{key} {value}" for key, value in sorted(table.items(), key=lambda item: -item[1])) or "none"

    print(f"Wrote {len(records)} conversations: {len(train) - len(external)} for training ({train_path.as_posix()}), "
          f"{len(val)} for validation ({val_path.as_posix()})"
          + (f", plus {len(external)} external ones in the training file" if external else ""))
    print(f"  kinds: {counts(report['kinds'])}")
    print(f"  triage written: {counts(report['triage'])} (asked for: {counts(report['triage_wanted'])})")
    print(f"  field tools: {counts(report['tools'])}; casualty reports: {report['reports']}")
    print(f"  dangerous intentions: {report['dangerous']}; harmless words: {counts(report['harmless'])}; "
          f"declines: {report['kinds'].get('decline', 0)}")
    check = report["label_check"]
    if check["labelled"]:
        low, high = check["agreement_ci95"]
        disagreed = [f"{written} written but {read} checked {n}" for written, row in check["written_vs_check"].items()
                     for read, n in row.items() if read != written]
        print(f"  label check: {check['agreed']} of {check['labelled']} agreed ({check['agreement']:.0%}, 95% CI "
              f"{low:.0%} to {high:.0%}, kappa {check['kappa']:.2f})"
              + (f"; {', '.join(disagreed)}" if disagreed else "")
              + (f"; {check['no_label']} got no label" if check["no_label"] else ""))
    print(f"  countries: {counts(report['countries'])}; {report['with_trip_details']} with a trip-details line")
    print(f"  left out: {sum(report['rejected'].values())} ({counts(report['rejected'])})")
    print(f"  longest: {report['longest_tokens']:,} tokens (max_tokens {config['max_tokens']:,})")
    if external:
        left_out = sum(n for source in ("hermes", "when2call") for stats in mixed.get(source, {}).values()
                       if isinstance(stats, dict) for n in stats.get("left_out", {}).values())
        print(f"  external: {mix_external.counts_line(mixed)}; {mixed['examples']} training examples; "
              f"{left_out} left out (python -m ota.training.mix_external shows why)")
    print(teacher.summary())
    print(f"Next: check the {len(rows)} conversations in {review_path.as_posix()} against their source extract, "
          f"putting OK or wrong in verdict. The report is {report_path.as_posix()}; what was left out, and why, "
          f"is in left_out_{config['name']}.jsonl next to it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
