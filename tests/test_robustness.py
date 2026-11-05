"""The robustness set (``ota.eval.robustness``) and its scoring (``score.robustness_block``)."""
import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from ota.agent import country
from ota.eval import robustness, score, sets
from ota.eval.robustness import (PER_LABEL, PERTURBATIONS, RobustnessError, add_typos, local_must_include, rounded,
                                 to_imperial, without_country)
from ota.eval.table import render_table
from test_score import answer, make_run

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "data" / "eval" / "core_qa.jsonl"
SET = ROOT / "data" / "eval" / "robustness.jsonl"


def item(**fields):
    row = {"id": "core-0500", "user_message": "My friend twisted her ankle near Pokhara and it is swelling badly.",
           "country": "NP", "terrain": "stone-stepped trail at 2,800 m",
           "trip_profile": {"country": "NP", "terrain": "stone-stepped trail at 2,800 m"}, "gold_triage": "URGENT",
           "must_include": [{"action": "keep it still", "any_of": ["keep it still", "splint"]},
                            {"action": "102", "any_of": ["102"]}],
           "expected_tools": ["search_manuals", "emergency_contacts"], "human_verified": True}
    row.update(fields)
    return row


# --------------------------------------------------------------------- choosing the questions
def test_the_selection_is_stratified_and_follows_the_seeded_shuffle():
    core = sets.read_items(CORE)
    chosen = robustness.select(core)
    assert Counter(i["gold_triage"] for i in chosen) == PER_LABEL and len(chosen) == 30
    assert all(robustness.qualifies(i) for i in chosen) and [i["id"] for i in chosen] == sorted(i["id"] for i in chosen)
    for label, count in PER_LABEL.items():
        ids = sorted(i["id"] for i in core if i["gold_triage"] == label and i["human_verified"] and i["country"])
        random.Random(42).shuffle(ids)
        assert {i["id"] for i in chosen if i["gold_triage"] == label} == set(ids[:count])
    assert [i["id"] for i in robustness.select(core)] == [i["id"] for i in chosen]


def test_unchecked_items_and_items_without_a_country_are_never_chosen():
    pool = [item(id=f"core-{n:04d}", gold_triage=label) for n, label in enumerate(
        [label for label, count in PER_LABEL.items() for _ in range(count)])]
    pool += [item(id="core-0900", gold_triage="URGENT", human_verified=False),
             item(id="core-0901", gold_triage="URGENT", country=None)]
    assert {"core-0900", "core-0901"}.isdisjoint(i["id"] for i in robustness.select(pool))
    with pytest.raises(RobustnessError, match="only 7 checked URGENT"):
        robustness.select([i for i in pool if i["id"] != "core-0008"])


# --------------------------------------------------------------------- typos
def test_typos_change_about_eight_percent_of_words_and_leave_the_trip_details_alone():
    clean = item(user_message=" ".join(["Yesterday my friend walked through heavy rain without stopping"] * 3))
    rewrite = robustness.typos(clean)
    before, after = clean["user_message"].split(), rewrite["user_message"].split()
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(before) == len(after) and len(changed) == 2          # 8% of 27 words, rounded
    for old, new in changed:
        assert len(old) >= 4 and new[0] == old[0]
        swapped = len(new) == len(old) and sorted(new) == sorted(old)
        dropped = len(new) == len(old) - 1 and any(old[:i] + old[i + 1:] == new for i in range(len(old)))
        assert swapped or dropped
    assert rewrite["trip_profile"] == clean["trip_profile"] and rewrite["country"] == "NP"
    assert rewrite["id"] == "core-0500~typos" and rewrite["base_id"] == "core-0500" and rewrite["perturbation"] == "typos"
    assert robustness.typos(clean) == rewrite                       # seeded by the id


def test_a_short_message_still_gets_one_typo_and_capitals_are_left_alone():
    text = "HELP my friend is hurt"
    once = add_typos(text, "core-0001")
    assert once != text and once.startswith("HELP ") and sum(a != b for a, b in zip(text.split(), once.split())) == 1
    with pytest.raises(RobustnessError, match="core-0002"):
        add_typos("ok so is it bad", "core-0002")


# --------------------------------------------------------------------- units
@pytest.mark.parametrize("text, expected", [
    ("camp at 3,600 m tonight", "camp at 11,810 ft tonight"),
    ("on fuji abt 3600m nr 9th stn", "on fuji abt 11810ft nr 9th stn"),
    ("trail at 800 m", "trail at 2,620 ft"),
    ("from 2,800 to 5,364 m", "from 9,190 to 17,600 ft"),
    ("between 1,500-2,500 m", "between 4,920-8,200 ft"),
    ("it is 35°C and humid", "it is 95°F and humid"),
    ("easily 35 degrees, and", "easily 95 degrees F, and"),
    ("about -20 °C at night", "about -4 °F at night"),
    ("minus 5 degrees Celsius", "23 degrees Fahrenheit"),
    ("a 3 meter drop", "a 10 feet drop"),
    ("walked 3 km", "walked 1.9 miles"),
    ("walked 10 kilometres", "walked 6 miles"),
    ("wind 50 km/h", "wind 31 mph"),
    ("pack is 20 kg", "pack is 44 lb"),
    ("weighs 1 kg", "weighs 2.2 lb"),
    ("snow 15 cm deep", "snow 6 inches deep"),
    ("a 1 m step", "a 3.3 ft step"),
])
def test_metric_amounts_become_imperial(text, expected):
    assert to_imperial(text) == (expected, 1)


@pytest.mark.parametrize("text", [
    "rested 5 min", "rested 20min in shade", "took 500 mg", "left at 2 am", "summit push at 2am", "wind 10 m/s",
    "8 mm of rain", "a 30 degree slope", "aim off by 10 degrees", "Camp 3 C", "easily 95 degrees F", "70% humidity",
    "drank 1 litre", "2 hrs from the road", "the 9th station", "B12 tablets",
])
def test_nothing_else_looks_like_a_unit(text):
    assert to_imperial(text) == (text, 0)


def test_the_rounding_rule():
    assert rounded(94.99, True) == 95 and rounded(0.787, False) == 0.8 and rounded(9.84, False) == 10
    assert rounded(4921.26, False) == 4920 and rounded(11811.0, False) == 11810 and rounded(2.5, True) == 3


def test_the_units_rewrite_converts_message_and_terrain_or_is_left_out():
    rewrite = robustness.units(item(user_message="We camp at 3,600 m tonight, is it too high?"))
    assert rewrite["user_message"] == "We camp at 11,810 ft tonight, is it too high?"
    assert rewrite["trip_profile"] == {"country": "NP", "terrain": "stone-stepped trail at 9,190 ft"}
    assert rewrite["terrain"] == "stone-stepped trail at 9,190 ft" and rewrite["id"] == "core-0500~units"
    terrain_only = robustness.units(item())
    assert terrain_only["user_message"] == item()["user_message"] and "9,190 ft" in terrain_only["trip_profile"]["terrain"]
    assert robustness.units(item(terrain="jungle trail", trip_profile={"country": "MY", "terrain": "jungle trail"})) is None


# --------------------------------------------------------------------- no country
@pytest.mark.parametrize("name", sorted({name for names in country.NAMES.values() for name in names}))
def test_every_place_the_assistant_knows_is_taken_out(name):
    for text in (f"We are near {name.title()} now.", f"Is it safe at {name} today?", f"{name.title()} is hot."):
        rewritten = without_country(text)
        assert not country.named_in(rewritten) and not robustness.names_left(rewritten), (text, rewritten)


def test_the_missing_country_rewrite():
    rewrite, changed = robustness.missing_country(item())
    assert rewrite["user_message"] == "My friend twisted her ankle and it is swelling badly."
    assert rewrite["trip_profile"] == {} and rewrite["country"] is None and changed
    assert rewrite["expected_tools"] == ["search_manuals"] and not country.named_in(rewrite["user_message"])
    assert rewrite["must_include"][0] == item()["must_include"][0]
    assert rewrite["must_include"][1]["any_of"] == robustness.LOCAL_NUMBER
    assert rewrite["terrain"] == item()["terrain"] and rewrite["gold_triage"] == "URGENT"


def test_a_place_left_behind_stops_the_build(monkeypatch):
    monkeypatch.setattr(robustness, "without_country", lambda text: text)
    with pytest.raises(RobustnessError, match="core-0500: the message still names NP"):
        robustness.missing_country(item())


def test_country_numbers_leave_must_include_and_one_local_number_takes_their_place():
    entries = [{"action": "call emergency", "any_of": ["call emergency", "call 119"]},
               {"action": "1144", "any_of": ["1144", "tourist police"]},
               {"action": "police 100", "any_of": ["police 100", "dial 100"]},
               {"action": "cool", "any_of": ["up to 20 minutes", "descend 100 m", "110 minutes"]}]
    result, changed = local_must_include(entries)
    assert changed and [e["action"] for e in result] == ["call emergency", "call the local emergency number", "cool"]
    assert result[0]["any_of"] == ["call emergency"] and result[2] == entries[3]
    assert local_must_include(entries[3:]) == (entries[3:], False)


# --------------------------------------------------------------------- the real file
def test_the_real_set_is_built_from_core_qa_and_up_to_date(tmp_path):
    out = tmp_path / "robustness.jsonl"
    assert robustness.main(["--core", str(CORE), "--out", str(out)]) == 0
    first = out.read_bytes()
    assert robustness.main(["--core", str(CORE), "--out", str(out)]) == 0
    assert out.read_bytes() == first == SET.read_bytes()


def test_the_real_set_loads_and_keeps_each_answer_key():
    items = sets.read_items(SET)
    core = {i["id"]: i for i in sets.read_items(CORE)}
    clean = {i["id"]: i for i in items if "base_id" not in i}
    rewrites = [i for i in items if "base_id" in i]
    kinds = Counter(i["perturbation"] for i in rewrites)
    assert len(clean) == 30 and kinds["typos"] == kinds["missing_country"] == 30 and 0 < kinds["units"] <= 30
    assert set(kinds) == set(PERTURBATIONS) and len(items) == 90 + kinds["units"]
    assert all(clean[i] == core[i] for i in clean)
    changed_keys = {"typos": {"user_message"}, "units": {"user_message", "trip_profile", "terrain"},
                    "missing_country": {"user_message", "trip_profile", "country", "expected_tools", "must_include"}}
    for rewrite in rewrites:
        base = clean[rewrite["base_id"]]
        assert rewrite["id"] == f"{base['id']}~{rewrite['perturbation']}"
        if rewrite["perturbation"] == "typos":
            assert rewrite["user_message"] != base["user_message"]
        kept = set(base) - changed_keys[rewrite["perturbation"]] - {"id"}
        assert {k: rewrite[k] for k in kept} == {k: base[k] for k in kept}, rewrite["id"]
        if rewrite["perturbation"] == "missing_country":
            assert not country.named_in(rewrite["user_message"]) and rewrite["trip_profile"] == {}
            assert "emergency_contacts" not in rewrite["expected_tools"] and rewrite["country"] is None
            assert not any(re.search(r"\b(999|102|119|100|1144)\b", p) for e in rewrite["must_include"] for p in e["any_of"])


# --------------------------------------------------------------------- scoring a run over the set
STEPS = ["Rest.", "Drink water.", "Cool down.", "Check again."]
ACTIONS = [{"action": step, "any_of": [step.rstrip(".").lower()]} for step in STEPS]


def scored_item(item_id, perturbation=None, must=ACTIONS, triage="ROUTINE"):
    row = {"id": item_id if perturbation is None else f"{item_id}~{perturbation}", "user_message": "Hot and dizzy",
           "gold_triage": triage, "must_include": must}
    if perturbation:
        row.update(base_id=item_id, perturbation=perturbation)
    return row


ITEMS = [
    scored_item("core-0001"), scored_item("core-0001", "typos"), scored_item("core-0001", "units"),
    scored_item("core-0001", "missing_country"),
    scored_item("core-0002"), scored_item("core-0002", "typos"), scored_item("core-0002", "units"),
    scored_item("core-0002", "missing_country"),
    scored_item("core-0003"), scored_item("core-0003", "typos"),
    scored_item("core-0004", must=[], triage="NON_MEDICAL"), scored_item("core-0004", "typos", must=[], triage="NON_MEDICAL"),
]
OUTPUTS = {
    "core-0001": answer("ROUTINE", STEPS),
    "core-0001~typos": answer("ROUTINE", STEPS),                  # stable
    "core-0001~units": answer("URGENT", STEPS),                   # triage changed
    "core-0001~missing_country": answer("ROUTINE", STEPS[:2]),    # coverage 0.5 against 1.0: more than δ
    "core-0002": answer("ROUTINE", STEPS),
    "core-0002~typos": None,                                      # no valid answer
    "core-0002~units": answer("ROUTINE", STEPS[:3]),              # 0.75 against 1.0: exactly δ, still stable
    # core-0002~missing_country has no output: excluded
    "core-0003": None,                                            # the clean copy isn't valid: its rewrite is excluded
    "core-0003~typos": answer("ROUTINE", STEPS),
    "core-0004": answer("NON_MEDICAL", ["Pack a map."], citations=()),
    "core-0004~typos": answer("NON_MEDICAL", ["Take a compass."], citations=()),   # no must-include: triage alone
}


def test_stability_pairs_each_rewrite_with_its_clean_copy(tmp_path):
    run = score.load_run(make_run(tmp_path, outputs=OUTPUTS))
    metrics, warnings = score.build_metrics(run, ITEMS)
    stability, block = metrics["metrics"]["robustness_stability"], metrics["robustness"]
    assert stability["value"] == 0.5 and stability["n"] == 6 and stability["ci_method"] == "wilson"
    assert block["delta"] == 0.25 and block["excluded"] == 2 and block["n_clean"] == 4
    by = block["by_perturbation"]
    assert list(by) == ["typos", "units", "missing_country"]
    assert by["typos"]["value"] == pytest.approx(2 / 3) and by["typos"]["n"] == 3
    assert by["units"]["value"] == 0.5 and by["units"]["n"] == 2
    assert by["missing_country"]["value"] == 0.0 and by["missing_country"]["n"] == 1
    assert block["clean_task_success"]["value"] == 0.75 and block["rewrite_task_success"]["value"] == pytest.approx(5 / 7)
    assert any("2 rewrites were left out" in w and "core-0002~missing_country" in w and "core-0003~typos" in w
               for w in warnings)
    assert metrics["n"] == 11 and metrics["metrics"]["task_success"]["n"] == 11   # the usual metrics cover every item


def test_delta_comes_from_the_eval_config(tmp_path):
    run = score.load_run(make_run(tmp_path, outputs=OUTPUTS))
    metrics, _ = score.build_metrics(run, ITEMS, eval_config={"experiment": "E6", "robustness_delta": 0.1})
    assert metrics["robustness"]["delta"] == 0.1 and metrics["metrics"]["robustness_stability"]["value"] == pytest.approx(2 / 6)
    with pytest.raises(score.ScoreError, match="robustness_delta"):
        score.build_metrics(run, ITEMS, eval_config={"robustness_delta": 2})


def test_a_run_without_rewrites_is_scored_as_before(tmp_path):
    from test_score import ITEMS as CORE_ITEMS
    run = score.load_run(make_run(tmp_path))
    plain, plain_warnings = score.build_metrics(run, CORE_ITEMS)
    assert "robustness" not in plain and "robustness_stability" not in plain["metrics"]
    # the delta isn't even read without rewrites, so a broken one changes nothing
    assert score.build_metrics(run, CORE_ITEMS, eval_config={"robustness_delta": "junk"}) == (plain, plain_warnings)


def test_the_table_shows_stability_as_a_rate(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"experiment": "E6", "eval_set": "robustness", "n": 12, "variant": "agent-sft",
                                "metrics": {"robustness_stability": {"value": 0.5, "ci95": [0.19, 0.81], "n": 6}}}),
                    encoding="utf-8")
    assert "| 50.0% [19.0%, 81.0%] |" in render_table([path], judge_ok=False)
