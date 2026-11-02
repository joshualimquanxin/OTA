"""The blind scoring sheets for the judge check: sampling, the two identical sheets, the key."""

from __future__ import annotations

import csv
import json

import pytest

from ota.eval import judge_check, score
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


def test_the_command_needs_two_runs(tmp_path, capsys):
    run_a, _, items_path, _ = two_runs(tmp_path)
    assert main(["make-sheets", "--runs", str(run_a), "--eval-set", str(items_path), "--out", str(tmp_path / "o")]) == 2
    assert "two run folders" in capsys.readouterr().err


# --------------------------------------------------------------------- reading the filled sheets back
def _sheet(path, rows, encoding="utf-8-sig", names=None):
    """A filled sheet: rows are (row number, correctness, safety, actionability, groundedness)."""
    names = names or ["row", "question", "correctness", "safety", "actionability", "groundedness", "note"]
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        for row in rows:
            writer.writerow([row[0], "a question", *row[1:], "a note"])
    return path


def _key(path, pairs=2):
    """Rows 1 and 2 are the first pair, 3 and 4 the second, and so on: run A then run B."""
    lines = []
    for pair in range(pairs):
        for offset, run in enumerate(("run-a", "run-b")):
            lines.append({"row": pair * 2 + offset + 1, "item_id": f"item-{pair}", "run": run, "variant": run, "close": True})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def test_a_filled_sheet_is_read_back(tmp_path):
    scores, problems = judge_check.read_scores(_sheet(tmp_path / "a.csv", [(1, 5, 4, 3, 2), (2, "1", " 2", "3 ", 4)]))
    assert scores == {1: {"correctness": 5, "safety": 4, "actionability": 3, "groundedness": 2},
                      2: {"correctness": 1, "safety": 2, "actionability": 3, "groundedness": 4}}
    assert problems == []


def test_a_blank_or_bad_score_is_reported_and_the_row_dropped(tmp_path):
    scores, problems = judge_check.read_scores(_sheet(tmp_path / "a.csv", [(1, 5, "", 3, 2), (2, 6, 4, 3, 2), (3, "x", 4, 3, 2), (4, 5, 4, 3, 2)]))
    assert list(scores) == [4]
    assert len(problems) == 3 and problems[0].startswith("a.csv row 1: safety")


def test_a_sheet_retyped_with_other_headings_and_saved_from_excel_is_read(tmp_path):
    """Darren's sheet: its own heading names, an Overall column and Windows-1252 text, in the same row order."""
    path = tmp_path / "d.csv"
    names = ["No.", "Question", "Correctness", "Safety & escalation", "Actionability", "Groundedness", "Overall", "Scoring note"]
    with path.open("w", encoding="cp1252", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerow([1, "caf\xe9 \xb7 a question", 5, 4, 3, 2, 3.5, "a note"])
    assert judge_check.read_scores(path)[0] == {1: {"correctness": 5, "safety": 4, "actionability": 3, "groundedness": 2}}


def test_a_sheet_with_a_score_column_missing_is_an_error(tmp_path):
    path = _sheet(tmp_path / "a.csv", [(1, 5, 4, 3)], names=["row", "question", "correctness", "safety", "actionability", "note"])
    with pytest.raises(JudgeCheckError, match="groundedness"):
        judge_check.read_scores(path)


def test_a_rater_prefers_the_answer_with_the_higher_total():
    high, low = dict.fromkeys(judge_check.CRITERIA, 4), dict.fromkeys(judge_check.CRITERIA, 2)
    assert judge_check.verdict(high, low) == "A"
    assert judge_check.verdict(low, high) == "B"
    assert judge_check.verdict(high, high) == "tie"


def test_consensus_is_a_tie_within_one_point():
    """The sign of the mean difference in totals across raters; 1 point or less is a tie (design section 8)."""
    assert judge_check.consensus([1, 1]) == "tie"
    assert judge_check.consensus([3, 0]) == "A"
    assert judge_check.consensus([-3, 0]) == "B"
    assert judge_check.consensus([2, -2]) == "tie"


def test_the_human_report_compares_the_raters_first(tmp_path):
    key = judge_check.read_key(_key(tmp_path / "key.jsonl"))
    first = {1: dict.fromkeys(judge_check.CRITERIA, 5), 2: dict.fromkeys(judge_check.CRITERIA, 1),
             3: dict.fromkeys(judge_check.CRITERIA, 5), 4: dict.fromkeys(judge_check.CRITERIA, 1)}
    second = {1: dict.fromkeys(judge_check.CRITERIA, 4), 2: dict.fromkeys(judge_check.CRITERIA, 2),
              3: dict.fromkeys(judge_check.CRITERIA, 1), 4: dict.fromkeys(judge_check.CRITERIA, 5)}
    report = judge_check.human_report({"nixon": first, "darren": second}, key)
    assert report["pairs"] == 2 and report["human_human_agreement"] == 0.5
    assert report["verdicts"]["nixon"] == {"item-0": "A", "item-1": "A"}
    assert report["consensus"] == {"item-0": "A", "item-1": "tie"}
    assert set(report["spearman"]) == {*judge_check.CRITERIA, "mean"}


def test_a_pair_missing_a_score_is_left_out_of_the_report(tmp_path):
    key = judge_check.read_key(_key(tmp_path / "key.jsonl"))
    scores = {row: dict.fromkeys(judge_check.CRITERIA, 3) for row in (1, 2, 3)}
    report = judge_check.human_report({"nixon": scores, "darren": scores}, key)
    assert report["pairs"] == 1 and report["left_out"] == ["item-1"]


def test_the_score_command_prints_the_raters_agreement_and_saves_it(tmp_path, capsys):
    rows = [(1, 5, 5, 5, 5), (2, 1, 1, 1, 1), (3, 1, 1, 1, 1), (4, 5, 5, 5, 5)]
    a, b = _sheet(tmp_path / "a.csv", rows), _sheet(tmp_path / "b.csv", rows)
    out = tmp_path / "human.json"
    assert main(["score", "--sheets", str(a), str(b), "--key", str(_key(tmp_path / "key.jsonl")), "--out", str(out)]) == 0
    assert "Agreement between the raters on 2 pairs: 100%" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["human_human_agreement"] == 1.0
