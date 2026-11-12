"""S7's miss report: only retrieval misses and noisy retrievals, with the queries and what came back."""
import csv
import json

import yaml

from ota.eval import miss_report

PIECES = [
    {"chunk_id": "src_s1_c01", "source_id": "src", "section": "Gold section",
     "char_start": 0, "char_end": 100, "text": "Keep still."},
    {"chunk_id": "src_s2_c01", "source_id": "src", "section": "Other section",
     "char_start": 100, "char_end": 200, "text": "Other text."},
    {"chunk_id": "src_s3_c01", "source_id": "src", "section": "Third section",
     "char_start": 200, "char_end": 300, "text": "Third."},
]
GOLD = [{"source_id": "src", "section": "Gold section", "char_start": 0, "char_end": 100}]
ANSWER = {"triage": "EMERGENCY", "steps": ["Call help."], "warnings": [], "citations": ["src_s2_c01"],
          "evacuate": {"recommended": True, "reason": "test"}, "casualty_report": None}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def make_run(tmp_path):
    pieces = tmp_path / "pieces.jsonl"
    write_jsonl(pieces, PIECES)
    eval_set = tmp_path / "core_qa.jsonl"
    write_jsonl(eval_set, [
        {"id": "miss", "user_message": "query one", "hazard": "snakebite", "country": "MY",
         "gold_triage": "EMERGENCY", "must_include": [{"action": "keep still", "any_of": ["keep still"],
                                                       "evidence": {"source_id": "src", "section": "Gold section"}}],
         "gold_evidence": GOLD},
        {"id": "noisy", "user_message": "query two", "hazard": "snakebite", "country": "MY",
         "gold_triage": "EMERGENCY", "must_include": [{"action": "call help", "any_of": ["call help"],
                                                       "evidence": {"source_id": "src", "section": "Gold section"}}],
         "gold_evidence": GOLD},
        {"id": "ok", "user_message": "query three", "hazard": "snakebite", "country": "MY",
         "gold_triage": "EMERGENCY", "must_include": [], "gold_evidence": GOLD},
    ])
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"variant_name": "tiny", "eval_set_path": str(eval_set)}),
                                     encoding="utf-8")
    write_jsonl(run / "outputs.jsonl", [
        {"item_id": "miss", "triage": "EMERGENCY", "model_triage": "EMERGENCY", "task_success": False,
         "failure_cause": "retrieval miss", "answer": ANSWER,
         "retrieved": [{"chunk_id": "src_s2_c01", "source_id": "src", "char_start": 100, "char_end": 200}]},
        {"item_id": "noisy", "triage": "EMERGENCY", "model_triage": "EMERGENCY", "task_success": False,
         "failure_cause": "noisy retrieval",
         "answer": {**ANSWER, "steps": ["Something else."], "citations": ["src_s2_c01"]},
         "retrieved": [{"chunk_id": "src_s1_c01", "source_id": "src", "char_start": 0, "char_end": 100},
                       {"chunk_id": "src_s2_c01", "source_id": "src", "char_start": 100, "char_end": 200}]},
        {"item_id": "ok", "triage": "EMERGENCY", "model_triage": "EMERGENCY", "task_success": True,
         "failure_cause": None, "answer": ANSWER,
         "retrieved": [{"chunk_id": "src_s1_c01", "source_id": "src", "char_start": 0, "char_end": 100}]},
    ])
    write_jsonl(run / "traces.jsonl", [
        {"item_id": "miss", "step": 1, "tool": "search_manuals", "ok": True,
         "args": {"query": "wrong query", "k": 3, "country": "MY"}, "result": "1 piece: src_s2_c01"},
        {"item_id": "noisy", "step": 1, "tool": "search_manuals", "ok": True,
         "args": {"query": "right query", "country": "MY"}, "result": "2 pieces: src_s1_c01, src_s2_c01"},
        {"item_id": "ok", "step": 1, "tool": "search_manuals", "ok": True,
         "args": {"query": "fine"}, "result": "1 piece: src_s1_c01"},
    ])
    return run, eval_set, pieces


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_returned_ids_reads_the_trace_result():
    assert miss_report.returned_ids("3 pieces: a_s1_c01, b_s2_c02") == ["a_s1_c01", "b_s2_c02"]
    assert miss_report.returned_ids("1 piece: a_s1_c01") == ["a_s1_c01"]
    assert miss_report.returned_ids("no pieces") == []
    assert miss_report.returned_ids("") == []


def test_gold_chunk_ids_finds_the_overlapping_piece():
    assert miss_report.gold_chunk_ids(GOLD, PIECES) == ["src_s1_c01"]


def test_only_retrieval_misses_and_noisy_retrievals_are_written(tmp_path, capsys):
    run, eval_set, pieces = make_run(tmp_path)
    out = tmp_path / "search_misses.csv"
    assert miss_report.main(["--run", str(run), "--eval-set", str(eval_set),
                             "--pieces", str(pieces), "--out", str(out)]) == 0
    rows = read_rows(out)
    assert [row["item_id"] for row in rows] == ["miss", "noisy"]
    assert all(row["cause"] == "" and row["note"] == "" for row in rows)
    printed = capsys.readouterr().out
    assert "2 misses" in printed and "retrieval miss 1" in printed and "noisy retrieval 1" in printed
    assert "a gold piece was retrieved on 1 of 2" in printed


def test_each_row_has_the_queries_gold_and_returned_sections(tmp_path):
    run, eval_set, pieces = make_run(tmp_path)
    out = tmp_path / "search_misses.csv"
    assert miss_report.main(["--run", str(run), "--eval-set", str(eval_set),
                             "--pieces", str(pieces), "--out", str(out)]) == 0
    miss, noisy = read_rows(out)
    searches = json.loads(miss["searches"])
    assert searches[0]["query"] == "wrong query" and searches[0]["country"] == "MY"
    assert searches[0]["returned_ids"] == ["src_s2_c01"]
    assert searches[0]["returned_sections"] == ["Other section"]
    assert json.loads(miss["gold_sections"])[0]["section"] == "Gold section"
    assert json.loads(miss["gold_chunk_ids"]) == ["src_s1_c01"]
    assert miss["gold_retrieved"] == "no" and miss["gold_cited"] == "no"
    assert json.loads(miss["returned_sections"]) == ["Other section"]
    assert json.loads(miss["answer_citations"]) == ["src_s2_c01"]
    assert json.loads(miss["answer_steps"]) == ["Call help."]
    assert noisy["gold_retrieved"] == "yes" and noisy["gold_cited"] == "no"
    assert noisy["coverage"] == "0.000"
    assert set(json.loads(noisy["returned_sections"])) == {"Gold section", "Other section"}


def test_an_item_with_no_search_call_has_empty_searches(tmp_path):
    run, eval_set, pieces = make_run(tmp_path)
    (run / "traces.jsonl").write_text("", encoding="utf-8")
    out = tmp_path / "search_misses.csv"
    assert miss_report.main(["--run", str(run), "--eval-set", str(eval_set),
                             "--pieces", str(pieces), "--out", str(out)]) == 0
    for row in read_rows(out):
        assert json.loads(row["searches"]) == []
        assert json.loads(row["returned_sections"]) == []


def test_rerunning_keeps_the_hand_labels(tmp_path):
    run, eval_set, pieces = make_run(tmp_path)
    out = tmp_path / "search_misses.csv"
    args = ["--run", str(run), "--eval-set", str(eval_set), "--pieces", str(pieces), "--out", str(out)]
    assert miss_report.main(args) == 0
    rows = read_rows(out)
    for row in rows:
        row["cause"], row["note"] = "wrong-part", "hand note"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    assert miss_report.main(args) == 0
    again = read_rows(out)
    assert [(row["item_id"], row["cause"], row["note"]) for row in again] == [
        ("miss", "wrong-part", "hand note"),
        ("noisy", "wrong-part", "hand note"),
    ]


def test_summarize_counts_the_causes_in_a_filled_csv(tmp_path, capsys):
    path = tmp_path / "filled.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "cause"])
        writer.writeheader()
        writer.writerows([
            {"item_id": "a", "cause": "wrong-hazard"},
            {"item_id": "b", "cause": "wrong-hazard"},
            {"item_id": "c", "cause": "other"},
            {"item_id": "d", "cause": ""},
        ])
    assert miss_report.main(["--summarize", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "  2  wrong-hazard" in printed and "  1  other" in printed
    assert "  1  (unlabelled)" in printed and "  4  rows" in printed


def test_a_missing_run_folder_is_an_error(tmp_path, capsys):
    assert miss_report.main(["--run", str(tmp_path / "missing")]) == 2
    assert "error:" in capsys.readouterr().err
