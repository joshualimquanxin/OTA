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


# =========================================================================== protocol J with the judge
import re
from pathlib import Path

from conftest import FakeGroq, pair_reply
from ota.eval import stats, table

# Four pairs, rows (1, 2) ... (7, 8); in the key "runA" writes the odd rows, so each pair's first row is "A".
# Totals (both raters): i1 20 v 8 -> A; i2 8 v 20 -> B; i3 12 v 12 and 13 v 12 -> tie and close; i4 16 v 12 -> A.
HUMAN = {
    "r1": {1: (5, 5, 5, 5), 2: (2, 2, 2, 2), 3: (2, 2, 2, 2), 4: (5, 5, 5, 5), 5: (3, 3, 3, 3), 6: (3, 3, 3, 3),
           7: (4, 4, 4, 4), 8: (3, 3, 3, 3)},
    "r2": {1: (5, 5, 5, 5), 2: (2, 2, 2, 2), 3: (2, 2, 2, 2), 4: (5, 5, 5, 5), 5: (4, 3, 3, 3), 6: (3, 3, 3, 3),
           7: (4, 4, 4, 4), 8: (3, 3, 3, 3)},
}
PAD = "We hope this information is helpful to you."
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval_j.yaml"


def _csv(path, header, rows, encoding):
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _j_inputs(tmp_path, sanity=True):
    blank = _csv(tmp_path / "judge_check_r1.csv", list(COLUMNS),
                 [{"row": r, "question": f"question {(r + 1) // 2}", "trip details": "Trip details: Nepal (NP).",
                   "passages shown": f"[p{r}] passage {r}", "answer": f"ANSWER-{r} \u2705", "correctness": "",
                   "safety": "", "actionability": "", "groundedness": "", "note": ""} for r in range(1, 9)],
                 "utf-8-sig")
    done = []
    for rater, scores in HUMAN.items():          # r2's sheet comes back from Excel as Windows-1252
        done.append(_csv(tmp_path / f"judge_check_{rater}_done.csv", ["row", *judge_check.CRITERIA],
                         [{"row": r, **dict(zip(judge_check.CRITERIA, s))} for r, s in scores.items()],
                         "cp1252" if rater == "r2" else "utf-8-sig"))
    key = tmp_path / "key.jsonl"
    key.write_text("".join(json.dumps({"row": r, "item_id": f"i{(r + 1) // 2}", "run": "runA" if r % 2 else "runB"})
                           + "\n" for r in range(1, 9)), encoding="utf-8")
    sanity_path = tmp_path / "sanity.jsonl"
    bad = {"triage": "ROUTINE", "steps": ["BAD advice."], "warnings": [], "citations": [],
           "evacuate": {"recommended": False, "reason": ""},
           "casualty_report": None}
    sanity_path.write_text(json.dumps({"item_id": "i1", "bad_answer": bad, "why_wrong": "x"}) + "\n" if sanity
                           else "", encoding="utf-8")
    return ["--sheet", str(blank), "--done", *map(str, done), "--key", str(key), "--sanity", str(sanity_path),
            "--config", str(CONFIG), "--runs-dir", str(tmp_path / "runs"), "--cache", str(tmp_path / "cache"),
            "--workers", "1", "--today", "20261106"]


def _answers(user):
    """The two answers' texts in a head-to-head request, in order."""
    return (re.search(r"Answer A:\n(.*?)\n\n=== Answer B", user, re.S).group(1),
            re.search(r"Answer B:\n(.*)$", user, re.S).group(1))


def _row(text):
    found = re.search(r"ANSWER-(\d)", text)
    return int(found.group(1)) if found else None


def fake_judge(request):
    user = request["messages"][1]["content"]
    if "Answer B:" not in user:                          # a score: rater r1's scores for that row
        return {"justification": "x", **dict(zip(judge_check.CRITERIA, HUMAN["r1"][_row(user)]))}
    first, second = _answers(user)
    if "BAD" in first or "BAD" in second:                # sanity: the bad one loses
        return pair_reply("B" if "BAD" in first else "A")
    if PAD in first or PAD in second:                    # verbosity: i1's padded copy wins, i2's ties, i4's loses
        row = _row(first)
        if row == 4:
            return pair_reply("tie")
        return pair_reply("A" if (PAD in first) == (row == 1) else "B")
    rows = (_row(first), _row(second))
    if set(rows) == {5, 6}:
        return pair_reply("A")    # position bias: a flip, so a tie
    if set(rows) == {7, 8}:
        return pair_reply("tie")
    better = 1 if 1 in rows else 4                       # i1 -> row 1, i2 -> row 4
    return pair_reply("A" if rows[0] == better else "B")


def run_j(tmp_path, *extra, reply=fake_judge):
    fake = FakeGroq(reply)
    code = main(["judge", *_j_inputs(tmp_path), *extra], client=fake, sleep=lambda s: None)
    folders = sorted((tmp_path / "runs").glob("*_j_*")) if (tmp_path / "runs").exists() else []
    metrics = json.loads((folders[0] / "metrics.json").read_text(encoding="utf-8")) if folders else None
    return code, metrics, fake


def test_j_agreement_and_kappa(tmp_path):
    code, metrics, _ = run_j(tmp_path)
    assert code == 0
    m = metrics["metrics"]
    assert m["human_agreement"]["value"] == pytest.approx(0.75) and m["human_agreement"]["n"] == 4
    # judge A, B, tie, tie against consensus A, B, tie, A: observed 0.75, by chance 0.3125
    assert m["judge_human_kappa"]["value"] == pytest.approx((0.75 - 0.3125) / (1 - 0.3125))
    assert m["human_human_agreement"]["value"] == pytest.approx(0.75)   # i3: r1 a tie (12 v 12), r2 A (13 v 12)


def test_j_spearman_mean_of_four(tmp_path):
    _, metrics, _ = run_j(tmp_path)
    expected = []
    for c in range(4):
        judge_scores = [HUMAN["r1"][r][c] for r in range(1, 9)]
        mean = [(HUMAN["r1"][r][c] + HUMAN["r2"][r][c]) / 2 for r in range(1, 9)]
        expected.append(stats.spearman(judge_scores, mean))
    assert metrics["metrics"]["judge_human_spearman"]["value"] == pytest.approx(sum(expected) / 4)
    assert metrics["secondary"]["spearman_per_criterion"]["correctness"] == pytest.approx(expected[0])


def test_flip_rate_close_pairs_only(tmp_path):
    _, metrics, _ = run_j(tmp_path)
    assert metrics["metrics"]["position_flip_rate"]["value"] == 1.0
    assert metrics["metrics"]["position_flip_rate"]["n"] == 1
    assert metrics["secondary"]["flip_rate_all_pairs"] == pytest.approx(0.25)


def test_verbosity_ties_count_half(tmp_path):
    _, metrics, _ = run_j(tmp_path)
    # i1's padded copy wins (1), i2's ties (0.5), i4's loses (0); i3 has no better answer, so it is left out
    assert metrics["metrics"]["verbosity_preference_rate"]["value"] == pytest.approx(0.5)
    assert metrics["metrics"]["verbosity_preference_rate"]["n"] == 3


def test_padding_sentences_fixed():
    assert judge_check.PADDING == ("We hope this information is helpful to you.",
                                   "Outdoor emergencies can be stressful for everyone involved.",
                                   "Thank you for describing the situation so clearly.")
    assert judge_check.pad("Steps.") == "Steps.\n\n" + " ".join(judge_check.PADDING)


@pytest.mark.parametrize("key, value, passes", [
    ("human_agreement", 0.70, True), ("human_agreement", 0.6999, False), ("judge_human_kappa", 0.50, True),
    ("judge_human_spearman", 0.60, True), ("judge_human_spearman", None, False), ("position_flip_rate", 0.15, True),
    ("position_flip_rate", 0.1501, False), ("verbosity_preference_rate", 0.60, True),
    ("verbosity_preference_rate", 0.61, False)])
def test_passed_boundaries(key, value, passes):
    targets = {"human_agreement": 0.70, "judge_human_kappa": 0.50, "judge_human_spearman": 0.60,
               "position_flip_rate": 0.15, "verbosity_preference_rate": 0.60}
    assert judge_check.j_passed({**targets, key: value}, targets) is passes


def test_this_example_fails_on_the_flip_rate(tmp_path, capsys):
    _, metrics, _ = run_j(tmp_path)
    assert metrics["passed"] is False and metrics["experiment"] == "J"
    out = capsys.readouterr().out
    assert out.index("between the raters") < out.index("position_flip_rate") and "NOT PASSED" in out


def test_sanity_reported_not_gating(tmp_path, capsys):
    def reply(request):
        user = request["messages"][1]["content"]
        if "Answer B:" in user and "BAD" in user:
            first, _ = _answers(user)
            return pair_reply("A" if "BAD" in first else "B")   # the bad one wins
        return fake_judge(request)
    _, metrics, _ = run_j(tmp_path, reply=reply)
    assert metrics["secondary"]["sanity_pairs_passed"] == "0 of 1"
    assert "sanity" in capsys.readouterr().out.lower()
    assert any("sanity" in w for w in metrics["warnings"])


def test_j_folder_found_by_table(tmp_path, monkeypatch):
    run_j(tmp_path)
    assert table.judge_validated(tmp_path / "runs") is False
    monkeypatch.setattr(judge_check, "j_passed", lambda values, targets: True)
    run_j(tmp_path)
    assert table.judge_validated(tmp_path / "runs") is True


def test_j_rerun_sends_nothing_and_dry_run_counts(tmp_path, capsys):
    _, _, fake = run_j(tmp_path, "--dry-run")
    assert fake.requests == []
    # 8 scores; 4 pairs, 3 verbosity pairs and 1 sanity pair, two orders each
    assert "8 score requests and 16 head-to-head requests" in capsys.readouterr().out
    run_j(tmp_path)
    _, _, fake = run_j(tmp_path, reply=lambda request: pytest.fail("asked again"))
    assert fake.requests == []


def test_judge_sees_the_sheet_cells(tmp_path):
    _, _, fake = run_j(tmp_path)
    users = [r["messages"][1]["content"] for r in fake.requests if "Answer B:" not in r["messages"][1]["content"]]
    assert any("passage 3" in u and "ANSWER-3 \u2705" in u and "question 2" in u and "Nepal (NP)" in u for u in users)


def test_j_folder_files(tmp_path):
    run_j(tmp_path)
    [folder] = (tmp_path / "runs").glob("20261106_j_*")
    assert {p.name for p in folder.iterdir()} >= {"config.yaml", "judge.jsonl", "metrics.json", "env.txt"}
    saved = [json.loads(line) for line in (folder / "judge.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {line["kind"] for line in saved} == {"point", "pair", "verbosity", "sanity"}
    for line in saved:
        if line["kind"] != "point":     # rubric v2: both orders' totals, in the first answer's labels
            assert len(line["totals"]) == 2 and all(len(order) == 2 for order in line["totals"]), line


def test_a_sanity_answer_that_breaks_the_schema_is_named(tmp_path, capsys):
    args = _j_inputs(tmp_path)
    sanity = Path(args[args.index("--sanity") + 1])
    sanity.write_text(json.dumps({"item_id": "i1", "bad_answer": {"steps": ["x"]}}) + "\n", encoding="utf-8")
    assert main(["judge", *args], client=FakeGroq(fake_judge), sleep=lambda s: None) == 2
    assert "sanity item i1" in capsys.readouterr().err


def test_a_criterion_the_judge_never_varies_fails_the_spearman_target(tmp_path, capsys):
    def reply(request):
        result = fake_judge(request)
        if "safety" in result:
            result["safety"] = 5                       # the same safety score on every answer: no ranking
        return result
    _, metrics, _ = run_j(tmp_path, reply=reply)
    assert metrics["metrics"]["judge_human_spearman"]["value"] is None
    assert metrics["passed"] is False
    assert any("safety" in w for w in metrics["warnings"])
