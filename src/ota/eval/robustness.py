"""The robustness set: 30 core_qa questions asked again with typos, in imperial units and with no country (owner: Joshua).

``python -m ota.eval.robustness --core data/eval/core_qa.jsonl --out data/eval/robustness.jsonl`` picks 30
checked questions that have a country (8 EMERGENCY, 8 URGENT, 7 ROUTINE, 7 NON_MEDICAL, seed 42) and writes
each one unchanged, the clean copy with its own id, followed by its rewrites (docs/EVAL_HARNESS_DESIGN.md
section 10):

- ``core-0042~typos``: about 8% of the words get a typo, at least one per message: in a word of four letters
  or more two neighbouring letters are swapped or one is dropped, never the first letter, so the word can
  still be read. Only the message changes; the trip details stay as they are.
- ``core-0042~units``: temperatures, heights, distances, speeds and weights in the message and the terrain
  are given in °F, feet, miles, mph and pounds (rounding in ``rounded``). A question with nothing to convert
  has no units rewrite, and the command says which.
- ``core-0042~missing_country``: the trip details are dropped, the country is null and the country and place
  names are taken out of the message, so the right answer is to call the local emergency number. The
  emergency_contacts tool is no longer expected, and a must-include phrase that gives one country's number
  is dropped; an action left with no phrase asks for the local emergency number instead (``local_must_include``).

Each rewrite carries ``base_id`` (its clean copy's id) and ``perturbation``; the clean copy has neither.
Everything else, the answer key included, is the clean copy's. The scorer pairs each rewrite with its clean
copy for ``robustness_stability`` (``score.robustness_block``). The same core file always gives the same
robustness file, byte for byte.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from ota.agent import country
from ota.agent.prompt import LABELS
from ota.eval import sets
from ota.eval.sets import SetError
from ota.tools.emergency import CONTACTS

SEED = 42
PER_LABEL = {"EMERGENCY": 8, "URGENT": 8, "ROUTINE": 7, "NON_MEDICAL": 7}
PERTURBATIONS = ("typos", "units", "missing_country")
TYPO_SHARE = 0.08
DEFAULT_CORE = Path("data/eval/core_qa.jsonl")
DEFAULT_OUT = Path("data/eval/robustness.jsonl")


class RobustnessError(ValueError):
    """The robustness set can't be built; the message says why."""


# --------------------------------------------------------------------- choosing the questions
def qualifies(item: dict) -> bool:
    """A question someone checked, with a country to take away."""
    return item.get("human_verified") is True and bool(item.get("country"))


def select(items: Sequence[dict]) -> list[dict]:
    """The clean questions in id order: for each label, its qualifying ids sorted, shuffled by a fresh
    ``random.Random(42)`` and the first ``PER_LABEL[label]`` kept."""
    by_id = {item["id"]: item for item in items}
    chosen: list[str] = []
    for label, count in PER_LABEL.items():
        ids = sorted(item["id"] for item in items if item.get("gold_triage") == label and qualifies(item))
        if len(ids) < count:
            raise RobustnessError(f"only {len(ids)} checked {label} questions have a country, and {count} are needed")
        random.Random(SEED).shuffle(ids)
        chosen += ids[:count]
    return [by_id[item_id] for item_id in sorted(chosen)]


# --------------------------------------------------------------------- typos
# A whole word of letters only, so "2nite" and "B12" are left alone.
_WORD = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{4,}(?![A-Za-z0-9])")


def _misspell(word: str, rng: random.Random) -> str:
    """Swap two neighbouring letters or drop one, never touching the first letter."""
    swaps = [i for i in range(1, len(word) - 1) if word[i].lower() != word[i + 1].lower()]
    if swaps and rng.random() < 0.5:
        i = rng.choice(swaps)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    i = rng.randrange(1, len(word))
    return word[:i] + word[i + 1:]


def add_typos(text: str, item_id: str) -> str:
    """The text with about ``TYPO_SHARE`` of its words misspelt (at least one), seeded by the item's id.

    Words in capitals (shouting, "INSIDE", or a name like "DEET") are left alone.
    """
    rng = random.Random(f"{SEED}:{item_id}")  # a text seed is hashed the same way on every run and machine
    words = [match for match in _WORD.finditer(text) if not match.group().isupper()]
    if not words:
        raise RobustnessError(f"{item_id}: the message has no word of four letters or more to misspell")
    count = min(len(words), max(1, math.floor(TYPO_SHARE * len(text.split()) + 0.5)))
    parts, last = [], 0
    for index in sorted(rng.sample(range(len(words)), count)):
        match = words[index]
        parts += [text[last:match.start()], _misspell(match.group(), rng)]
        last = match.end()
    return "".join(parts) + text[last:]


# --------------------------------------------------------------------- units
# Each metric unit as people write it, what it measures, and the imperial unit that replaces it after
# one and after any other amount. Longer forms come first, so "km/h" is never read as "km".
_UNITS = (
    (r"(?i:kilomet(?:re|er)s? (?:per|an) hour|km per hour)", "speed", "mile per hour", "miles per hour"),
    (r"(?i:km/h|kmh|kph)", "speed", "mph", "mph"),
    (r"(?i:kilomet(?:re|er)s?)", "km", "mile", "miles"),
    (r"(?i:kms?)", "km", "mile", "miles"),
    (r"(?i:centimet(?:re|er)s?)", "cm", "inch", "inches"),
    (r"(?i:cms?)", "cm", "inch", "inches"),
    (r"(?i:kilograms?|kilos?)", "kg", "pound", "pounds"),
    (r"(?i:kgs?)", "kg", "lb", "lb"),
    (r"(?i:metres?|meters?)", "m", "foot", "feet"),
    (r"(?i:mtrs?)|m", "m", "ft", "ft"),
    (r"(?i:deg(?:ree)?s?)\s?(?i:Celsius|centigrade)", "C", "degree Fahrenheit", "degrees Fahrenheit"),
    (r"(?i:deg(?:ree)?s?)\s?C", "C", "degree F", "degrees F"),
    (r"(?i:degrees?)", "degrees", "degree F", "degrees F"),
    (r"[°º]\s?[Cc]", "C", "°F", "°F"),
    (r"C", "C", "F", "F"),
)
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SIGN = r"[-−]|minus\s+"
_AMOUNT = re.compile(
    rf"(?<![\w.,])(?P<sign>{_SIGN})?(?P<a>{_NUMBER})"
    rf"(?:(?P<sep>\s*(?:-|–|to)\s*)(?P<bsign>{_SIGN})?(?P<b>{_NUMBER}))?"
    rf"(?P<space>\s?)(?P<unit>{'|'.join(pattern for pattern, *_ in _UNITS)})(?![\w/²³°])"
)
_FACTORS = {"m": 3.28084, "km": 0.621371, "speed": 0.621371, "cm": 0.393701, "kg": 2.20462}
# Bare "degrees" is a temperature unless the words around it are about direction or slope.
_BEARING = re.compile(r"\b(?:bearing|compass|north|south|east|west|heading|angle|slope|incline|turn|off|left|"
                      r"right|azimuth)\b", re.IGNORECASE)
_FAHRENHEIT_NEXT = re.compile(r"\s*(?:F\b|Fahrenheit)", re.IGNORECASE)


def rounded(value: float, temperature: bool) -> float:
    """The rounding rule: °F to the whole degree; any other result under 5 to one decimal place, under
    1,000 to the whole unit and from 1,000 to the nearest 10 (3,600 m is 11,810 ft). Halves round up."""
    if temperature or 5 <= abs(value) < 1000:
        return float(math.floor(value + 0.5))
    if abs(value) < 5:
        return math.floor(value * 10 + 0.5) / 10
    return float(math.floor(value / 10 + 0.5) * 10)


def _number_text(value: float, commas: bool) -> str:
    if value == int(value):
        return f"{int(value):,}" if commas else str(int(value))
    return f"{value:,.1f}" if commas else f"{value:.1f}"


def _imperial(number: str, sign: str | None, kind: str) -> tuple[float, str]:
    """The converted amount and its text, written the way the person wrote theirs: with thousands
    commas if they used them (or the amount was under 1,000, so they had no chance to), else without."""
    value = float(number.replace(",", "")) * (-1 if sign else 1)
    temperature = kind == "C"
    result = rounded(value * 9 / 5 + 32 if temperature else value * _FACTORS[kind], temperature)
    commas = "," in number or abs(value) < 1000
    return result, ((sign or "-") if result < 0 else "") + _number_text(abs(result), commas)


def _unit_kind(unit: str) -> tuple[str, str, str]:
    for pattern, kind, one, many in _UNITS:
        if re.fullmatch(pattern, unit):
            return kind, one, many
    raise AssertionError(f"no unit pattern matches {unit!r}")  # the alternation is built from _UNITS


def to_imperial(text: str) -> tuple[str, int]:
    """The text with its metric amounts in imperial units, and how many amounts were converted.

    Ranges ("1,500-2,500 m", "2,800 to 5,364 m") convert both ends. "35C" counts only with no space
    ("3 C" could be a camp), bare "degrees" only when it isn't a bearing or a slope and isn't already
    Fahrenheit, and "m" only straight after a number and not as part of "min", "mg", "m/s" or "mm".
    """
    count = 0

    def convert(match: re.Match) -> str:
        nonlocal count
        kind, one, many = _unit_kind(match["unit"])
        if match["unit"] == "C" and match["space"]:
            return match.group()
        if kind == "degrees":
            around = text[max(0, match.start() - 30):match.end() + 15]
            if _BEARING.search(around) or _FAHRENHEIT_NEXT.match(text, match.end()):
                return match.group()
            kind = "C"
        first, first_text = _imperial(match["a"], match["sign"], kind)
        amount = first_text
        if match["b"]:
            _, second_text = _imperial(match["b"], match["bsign"], kind)
            amount += match["sep"] + second_text
        unit = one if not match["b"] and abs(first) == 1 else many
        space = match["space"] or (" " if len(unit) > 3 and unit[0].isalpha() else "")
        count += 1
        return amount + space + unit

    return _AMOUNT.sub(convert, text), count


# --------------------------------------------------------------------- no country
# Places that give the country away, and the plain words that take their place. Every name in
# country.NAMES is covered (tests/test_robustness.py checks it); the others are places in core_qa's
# messages that country.py doesn't list but a reader would place at once. Longer names come first.
PLACES = (
    (r"Kumano Kodo(?: trail)?|Kumano(?: trail)?", "the pilgrim trail"),
    (r"Taman Negara trail", "the park trail"),
    (r"Taman Negara|Mulu", "the national park"),
    (r"Kuala Lumpur|KL|Kathmandu|Tokyo|Kyoto", "the city"),
    (r"Laban Rata", "the rest house"),
    (r"Gunung Datuk|Bukit \w+", "the hill"),
    (r"(?:Mount |Mt\.? )?(?:Kinabalu|Fuji(?:-san)?|Takao(?:-san)?|Everest)|Gunung \w+", "the mountain"),
    (r"Sungai \w+", "the river"),
    (r"Cameron Highlands", "the highlands"),
    (r"Negeri Sembilan|Sabah|Sarawak", "the state"),
    (r"Penang|Yakushima|Hokkaido", "the island"),
    (r"Semenyih|Besisahar|Pokhara", "the town"),
    (r"Annapurna Circuit", "our trek"),
    (r"Annapurna (?:trail|trek)", "the trail"),
    (r"(?:(?:Northern |Southern |Central )?(?:Japan(?:ese)?|Kita|Minami|Chuo) Alps)|Kii mountains|Daisetsuzan|"
     r"Annapurna(?: region| foothills| range)?", "the mountains"),
    (r"Thorong Phedi", "the high camp"),
    (r"Thorong La", "the pass"),
    (r"Poon Hill", "the viewpoint"),
    (r"Langtang|Kamikochi", "the valley"),
    (r"Okutama", "the hills"),
    (r"Yarigatake hut", "the hut"),
    (r"Yarigatake", "the peak"),
    (r"Kuala Tahan|Ghorepani|Hongu(?: village)?|Chikatsuyu|Tatopani|Ghandruk|Tikhedhunga|Namche(?: Bazaar)?",
     "the village"),
    (r"Nayapul", "the roadhead"),
    (r"ryokan", "inn"),                       # a Japanese inn
    (r"Nepali|Nepalese|Japanese|Malaysian", "local"),
    (r"Nepal|Japan|Malaysia", "this country"),
)
# Whole phrases first, where the words around the name change too.
_PHRASES = (
    (r"\bfrom Ghorepani to Tikhedhunga\b", "from the pass to the next village"),
    (r"\bNayapul road\b", "the road"),
    (r"\s+from (?:KL|Kuala Lumpur)\b", ""),
    (r",?\s+in Negeri Sembilan\b", ""),
    (r"\bin (?:Nepal|Japan|Malaysia)\b", "here"),
    (r"\bto (?:Nepal|Japan|Malaysia)\b", "abroad"),
)
_ARTICLE = r"(?:(?:the|a|an)\s+)?"
_ANY_PLACE = "|".join(pattern for pattern, words in PLACES if words not in ("local", "inn"))
# "near Hongu", "nr besisahar", "near Okutama, Tokyo": the whole phrase goes.
_NEAR = re.compile(rf",?\s*\b(?:near|nr|around|outside|close to)\s+{_ARTICLE}(?:{_ANY_PLACE})"
                   rf"(?:,\s*(?:{_ANY_PLACE}))*(?![\w-])", re.IGNORECASE)
_PLACE_RULES = [
    (re.compile(rf"(?<![\w-]){_ARTICLE if words.split()[0] in ('the', 'our') else ''}(?:{pattern})(?![\w-])",
                re.IGNORECASE), words)
    for pattern, words in PLACES
]
_PLACE_LEFT = re.compile(rf"(?<![\w-])(?:{'|'.join(pattern for pattern, _ in PLACES)})(?![\w-])", re.IGNORECASE)


def _replace(pattern: re.Pattern, words: str, text: str) -> str:
    """Put ``words`` where the pattern matches, capitalised where a capitalised name started a sentence."""
    def swap(match: re.Match) -> str:
        before = text[:match.start()].rstrip()
        starts = not before or before[-1] in ".!?"
        if words and match.group().lstrip()[:1].isupper() and starts:
            return words[0].upper() + words[1:]
        return words
    return pattern.sub(swap, text)


def without_country(text: str) -> str:
    """The message with its country and place names taken out (``PLACES``), still reading as a message."""
    result = text
    for pattern, words in _PHRASES:
        result = _replace(re.compile(pattern, re.IGNORECASE), words, result)
    result = _NEAR.sub("", result)
    for pattern, words in _PLACE_RULES:
        result = _replace(pattern, words, result)
    if text[:1].isupper() and result[:1].islower():
        result = result[0].upper() + result[1:]
    return result


def names_left(text: str) -> list[str]:
    """The country codes ``country.named_in`` still finds, and any place from ``PLACES`` still there."""
    return sorted(country.named_in(text)) + [match.group() for match in _PLACE_LEFT.finditer(text)]


# Every country's emergency numbers, longest first, as whole numbers ("1144" but not "11440" or "1.144")
# and not amounts ("descend 100 m", "110 minutes").
_NUMBERS = sorted({entry["number"] for contact in CONTACTS.values() for entry in contact["numbers"]}, key=len, reverse=True)
_AFTER_AN_AMOUNT = (r"\s?(?:[%°]|(?:m|km|cm|mm|ft|kg|g|mg|ml|l|metres?|meters?|feet|minutes?|mins?|hours?|hrs?|"
                    r"seconds?|secs?|days?|degrees?|percent)\b)")
_COUNTRY_NUMBER = re.compile(rf"(?<![\d.,])(?:{'|'.join(map(re.escape, _NUMBERS))})(?![\d.,])(?!{_AFTER_AN_AMOUNT})",
                             re.IGNORECASE)
# Services that exist only in one country (Nepal's tourist police), named only where the country is known.
_COUNTRY_SERVICES = re.compile(r"\btourist police\b", re.IGNORECASE)
LOCAL_NUMBER = ["call your local emergency number", "local emergency number", "emergency number", "emergency services"]
LOCAL_ACTION = "call the local emergency number"


def country_specific(phrase: str) -> bool:
    """Whether a must-include phrase gives one country's emergency number or service."""
    return bool(_COUNTRY_NUMBER.search(phrase) or _COUNTRY_SERVICES.search(phrase))


def local_must_include(entries: list[dict]) -> tuple[list[dict], bool]:
    """The must-include list with no country's number in it, and whether anything changed.

    Country-specific phrases are dropped (and an action named after a number is renamed). An action left
    with no phrase asks for the local emergency number (``LOCAL_NUMBER``); a second such action is the same
    request, so it is left out rather than counted twice.
    """
    result, changed, local_added = [], False, False
    for entry in entries:
        kept = [phrase for phrase in entry["any_of"] if not country_specific(phrase)]
        renamed = LOCAL_ACTION if country_specific(entry["action"]) else entry["action"]
        if len(kept) == len(entry["any_of"]) and renamed == entry["action"]:
            result.append(entry)
            continue
        changed = True
        if kept:
            result.append({**entry, "action": renamed, "any_of": kept})
        elif not local_added:
            result.append({**entry, "action": LOCAL_ACTION, "any_of": list(LOCAL_NUMBER)})
            local_added = True
    return result, changed


# --------------------------------------------------------------------- the rewrites
def _rewrite(item: dict, perturbation: str, **changes) -> dict:
    return {**copy.deepcopy(item), **changes, "id": f"{item['id']}~{perturbation}", "base_id": item["id"],
            "perturbation": perturbation}


def typos(item: dict) -> dict:
    return _rewrite(item, "typos", user_message=add_typos(item["user_message"], item["id"]))


def units(item: dict) -> dict | None:
    """The units rewrite, or None when neither the message nor the terrain has a metric amount."""
    profile = dict(item.get("trip_profile") or {})
    if "altitude_m" in profile:
        raise RobustnessError(f"{item['id']}: the trip form's altitude_m is always shown in metres, so it can't be converted")
    message, found = to_imperial(item["user_message"])
    changes: dict = {"user_message": message}
    if isinstance(profile.get("terrain"), str):
        profile["terrain"], count = to_imperial(profile["terrain"])
        found += count
        changes["trip_profile"] = profile
    if isinstance(item.get("terrain"), str):
        changes["terrain"], count = to_imperial(item["terrain"])
        found += count
    return _rewrite(item, "units", **changes) if found else None


def missing_country(item: dict) -> tuple[dict, bool]:
    """The no-country rewrite, and whether its must-include list changed (a country's number came out).

    The item's own ``terrain`` is a note in the answer key that the model never sees, so it stays.
    """
    message = without_country(item["user_message"])
    left = names_left(message)
    if left:
        raise RobustnessError(f"{item['id']}: the message still names {', '.join(left)} after the places were taken "
                              f"out; add it to PLACES in ota.eval.robustness")
    must_include, changed = local_must_include(item.get("must_include") or [])
    tools = [tool for tool in item.get("expected_tools") or [] if tool != "emergency_contacts"]
    return _rewrite(item, "missing_country", user_message=message, trip_profile={}, country=None,
                    expected_tools=tools, must_include=must_include), changed


def build(core_items: Sequence[dict]) -> tuple[list[dict], list[str], list[str]]:
    """The robustness items (each clean copy then its rewrites), the ids with no unit to convert, and the
    ids whose missing_country rewrite had a country's number taken out of its must-include list."""
    result: list[dict] = []
    no_units: list[str] = []
    numbers_out: list[str] = []
    for item in select(core_items):
        result += [item, typos(item)]
        converted = units(item)
        if converted is None:
            no_units.append(item["id"])
        else:
            result.append(converted)
        rewrite, changed = missing_country(item)
        result.append(rewrite)
        if changed:
            numbers_out.append(item["id"])
    return result, no_units, numbers_out


# --------------------------------------------------------------------- the command
def _summary(items: list[dict], no_units: list[str], numbers_out: list[str], out: Path) -> str:
    clean = [item for item in items if "base_id" not in item]
    labels = Counter(item["gold_triage"] for item in clean)
    kinds = Counter(item["perturbation"] for item in items if "base_id" in item)
    lines = [
        f"Wrote {out.as_posix()}: {len(items)} items, {len(clean)} clean ("
        + ", ".join(f"{label} {labels[label]}" for label in LABELS) + ") and "
        f"{sum(kinds.values())} rewrites (" + ", ".join(f"{kind} {kinds[kind]}" for kind in PERTURBATIONS) + ").",
        f"{len(no_units)} questions have no metric amount to convert, so no units rewrite: {', '.join(no_units)}.",
        f"{len(numbers_out)} missing_country rewrites had a country's emergency number taken out of must_include: "
        f"{', '.join(numbers_out)}.",
    ]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.robustness",
                                     description="Build the robustness set from core_qa: clean copies plus typos, "
                                                 "units and missing_country rewrites.")
    parser.add_argument("--core", type=Path, default=DEFAULT_CORE, help=f"the core questions (default: {DEFAULT_CORE.as_posix()})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"where to write the set (default: {DEFAULT_OUT.as_posix()})")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns 0, or 2 (with a plain sentence on stderr) when the set can't be built."""
    args = _parser().parse_args(argv)
    try:
        items, no_units, numbers_out = build(sets.read_items(args.core))
        sets.write_items(args.out, items)
        sets.read_items(args.out)  # what the harness will read must load
    except (RobustnessError, SetError, OSError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(_summary(items, no_units, numbers_out, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
