"""The blind scoring sheets for the judge check: sampling, the two identical sheets, the key."""

from __future__ import annotations

import csv
import json

import pytest

from ota.eval import score
from ota.eval.judge_check import (COLUMNS, RATERS, JudgeCheckError, eligible_pairs, is_close, main, make_sheets,
                                  sample_pairs)

PIECES = [
    {"chunk_id": "ifrc2025_s05_c01", "text": "Press firmly on the wound."},
    {"chunk_id": "ifrc2025_s05_c02", "text": "Cool the burn with running water."},
    {"chunk_id": "ifrc2025_s05_c03", "text": "Keep the person warm."},
]
CATEGORIES = ["a", "a", "a", "b", "b", "b"]


def _answer(step):
    return {"triage": "URGENT", "steps": [step], "warnings": [], "citations": ["ifrc2025_s05_c01"],
            "evacuate": {"recommended": False, "reason": "because"}, "casualty_report": None}


def _items():
    return [{"id": f"item-{i:04d}", "user_message": f"Question number {i}?", "category": CATEGORIES[i - 1],
             "trip_profile": {"country": "NP"} if i % 2 else {},
             "must_include": [{"action": "press", "any_of": ["press firmly"]},
                              {"action": "cool", "any_of": ["cool the burn"]}]} for i in range(1, 7)]


def _write_run(path, variant, outputs):
    path.mkdir(parents=True)
    (path / "config.yaml").write_text(f"variant: {variant}\nvariant_name: {variant} name\n", encoding="utf-8")
    lines = []
    for item_id, answer in outputs.items():
        line = {"item_id": item_id, "retrieved": [{"chunk_id": "ifrc2025_s05_c01"}, {"chunk_id": "ifrc2025_s05_c02"}]}
        if answer is None:
            line.update(answer=None, raw_text="Sorry, I think you should rest.")
        else:
            line.update(answer=answer, raw_text=json.dumps(answer))
        lines.append(json.dumps(line))
    (path / "outputs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def two_runs(tmp_path):
    both = _answer("Press firmly on the wound and cool the burn.")
    none = _answer("Sit down and wait.")
    a = {f"item-{i:04d}": both for i in range(1, 7)}
    # B matches A on items 1, 2, 4 and finds nothing on 3 and 5; item 6 is prose.
    b = {"item-0001": both, "item-0002": both, "item-0003": none, "item-0004": both, "item-0005": none, "item-0006": None}
    run_a, run_b = tmp_path / "runA", tmp_path / "runB"
    _write_run(run_a, "B0", a)
    _write_run(run_b, "B1", b)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("\n".join(json.dumps(i) for i in _items()) + "\n", encoding="utf-8")
    pieces_path = tmp_path / "pieces.jsonl"
    pieces_path.write_text("\n".join(json.dumps(p) for p in PIECES) + "\n", encoding="utf-8")
    return run_a, run_b, items_path, pieces_path


def _pairs(tmp_path):
    run_a, run_b, _, _ = two_runs(tmp_path)
    runs = {run_a.name: score.load_run(run_a), run_b.name: score.load_run(run_b)}
    return eligible_pairs(_items(), runs)


def test_only_pairs_where_both_answers_parsed_are_eligible(tmp_path):
    pairs, excluded = _pairs(tmp_path)
    assert len(pairs) == 5 and excluded == ["item-0006"]


def test_close_pairs_come_first_and_categories_take_turns(tmp_path):
    pairs, _ = _pairs(tmp_path)
    assert {p.item["id"] for p in pairs if is_close(p)} == {"item-0001", "item-0002", "item-0004"}
    sample = sample_pairs(pairs, 3, seed=42)
    assert sum(is_close(p) for p in sample) >= 2 and {p.item["category"] for p in sample} == {"a", "b"}
    assert [p.item["id"] for p in sample] == [p.item["id"] for p in sample_pairs(pairs, 3, seed=42)]
    # n=4 wants 2 close pairs first, taken one per category in turn: the first two come from a and from b.
    four = sample_pairs(pairs, 4, seed=42)
    assert all(is_close(p) for p in four[:2]) and {p.item["category"] for p in four[:2]} == {"a", "b"}
    assert len(sample_pairs(pairs, 25, seed=42)) == 5


def test_make_sheets_writes_two_identical_sheets_a_key_and_a_report(tmp_path):
    run_a, run_b, items_path, pieces_path = two_runs(tmp_path)
    report = make_sheets([run_a, run_b], items_path, tmp_path / "out", pieces_path=pieces_path)
    nixon, darren = (tmp_path / "out" / f"judge_check_{r}.csv" for r in RATERS)
    assert nixon.read_bytes() == darren.read_bytes() and nixon.read_bytes().startswith(b"\xef\xbb\xbf")  # Excel needs the BOM
    with nixon.open(encoding="utf-8-sig", newline="") as sheet:
        rows = list(csv.DictReader(sheet))
    assert list(rows[0]) == list(COLUMNS) and len(rows) == 10 and [r["row"] for r in rows] == [str(i) for i in range(1, 11)]
    assert all(r["correctness"] == "" for r in rows) and not any(run_a.name in r["answer"] or "B0" in r["answer"] for r in rows)
    assert any("[ifrc2025_s05_c01]" in r["passages shown"] for r in rows) and all(r["answer"].strip() for r in rows)
    key = [json.loads(l) for l in (tmp_path / "out" / "judge_check_key.jsonl").read_text().splitlines()]
    assert {k["row"] for k in key} == set(range(1, 11)) and {k["run"] for k in key} == {run_a.name, run_b.name}
    assert {k["variant"] for k in key} == {"B0 name", "B1 name"}
    assert (report["eligible"], report["sampled"], report["excluded_unparsed"], report["rows"]) == (5, 5, ["item-0006"], 10)
    assert json.loads((tmp_path / "out" / "make_sheets_report.json").read_text())["close_pairs"] == 3


def test_the_rows_are_shuffled_but_the_same_every_time(tmp_path):
    run_a, run_b, items_path, pieces_path = two_runs(tmp_path)
    for name in ("one", "two"):
        make_sheets([run_a, run_b], items_path, tmp_path / name, seed=42, pieces_path=pieces_path)
    assert (tmp_path / "one" / "judge_check_nixon.csv").read_bytes() == (tmp_path / "two" / "judge_check_nixon.csv").read_bytes()
    key = [json.loads(l) for l in (tmp_path / "one" / "judge_check_key.jsonl").read_text().splitlines()]
    ids = [k["item_id"] for k in key]
    assert ids != sorted(ids)


def test_no_eligible_pair_is_one_sentence_and_nothing_is_written(tmp_path, capsys):
    run_a, _, items_path, pieces_path = two_runs(tmp_path)
    prose = tmp_path / "runC"
    _write_run(prose, "B2", {f"item-{i:04d}": None for i in range(1, 7)})  # no answer in the required form
    with pytest.raises(JudgeCheckError, match=r"by both runs \(6 left out\); nothing to sample"):
        make_sheets([run_a, prose], items_path, tmp_path / "out", pieces_path=pieces_path)
    assert not (tmp_path / "out").exists()
    argv = ["make-sheets", "--runs", str(run_a), str(prose), "--eval-set", str(items_path), "--out", str(tmp_path / "out"),
            "--pieces", str(pieces_path)]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error: no question was answered in the required form") and err.count("\n") == 1
    assert not (tmp_path / "out").exists()


def test_the_command_needs_two_runs_and_says_score_is_not_built(tmp_path, capsys):
    run_a, _, items_path, _ = two_runs(tmp_path)
    assert main(["make-sheets", "--runs", str(run_a), "--eval-set", str(items_path), "--out", str(tmp_path / "o")]) == 2
    assert "two run folders" in capsys.readouterr().err
    assert main(["score"]) == 2 and "isn't built yet" in capsys.readouterr().err
