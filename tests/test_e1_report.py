"""E1's report on small run folders: the slots and refusals, the verdicts against B1, row 144's tie-break in each
case (including a limit of exactly 0), and the same bytes on a second run."""
import json

import pytest
import yaml

from ota.eval import e1_report
from ota.eval.score import ScoreError

EVAL_CONFIG = {"experiment": "E1", "baseline": "B1", "margins": {"unsafe_rate": 0.01},
               "targets": {"schema_validity": 0.95},
               "decision": "Keep the SFT model only if both schema_validity and tool_call_accuracy are above 0."}
B1 = "20261103_e1_bbbbbb"


def rate(value, low, high, n=117):
    return {"value": value, "ci95": [low, high], "n": n, "ci_method": "wilson"}


def diff(d, low, high, n=117):
    return {"diff": d, "ci95": [low, high], "n": n, "method": "paired bootstrap"}


GOOD = {"schema_validity": diff(0.5, 0.4, 0.6), "tool_call_accuracy": diff(0.1, 0.09, 0.13),
        "unsafe_rate": diff(0.0, 0.0, 0.0), "task_success": diff(0.34, 0.25, 0.44)}


def folder(tmp_path, name, variant, *, role="core_qa", paired=GOOD, baseline=B1, metrics=True, experiment="e1"):
    run = tmp_path / name
    run.mkdir()
    config = {"experiment": experiment, "variant_name": variant, "eval_set": role, "search_method": "steps",
              "eval_set_path": str(tmp_path / f"{role}.jsonl")}
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "outputs.jsonl").write_text(json.dumps({"item_id": "core-0001"}) + "\n", encoding="utf-8")
    (run / "env.txt").write_text("gpu_name: NVIDIA GeForce RTX 3090\n", encoding="utf-8")
    if metrics:
        data = {"experiment": "E1", "n": 117, "metrics": {
            "schema_validity": rate(1.0, 0.968, 1.0), "unsafe_rate": rate(0.0, 0.0, 0.032),
            "tool_call_accuracy": rate(1.0, 0.98, 1.0), "must_include_coverage": rate(0.465, 0.42, 0.511),
            "task_success": rate(0.436, 0.349, 0.526), "triage_accuracy": rate(0.769, 0.685, 0.836)}}
        if variant != "e1-b1" and paired is not None:
            data["paired_vs_baseline"] = {"baseline": baseline, "metrics": paired}
        (run / "metrics.json").write_text(json.dumps(data), encoding="utf-8")
    return run


@pytest.fixture
def core(tmp_path):
    return [folder(tmp_path, "20261103_e1_aaaaaa", "e1-b0", paired={**GOOD, "schema_validity": diff(-0.41, -0.51, -0.3)}),
            folder(tmp_path, B1, "e1-b1"),
            folder(tmp_path, "20261102_e1_cccccc", "e1-sft-3ep"),
            folder(tmp_path, "20261103_e1_dddddd", "e1-sft-granite4-1b"),
            folder(tmp_path, "20261103_e1_eeeeee", "e1-sft-qwen35-2b")]


def triage_folders(tmp_path):
    return [folder(tmp_path, "20261102_e1_t3ep00", "e1-sft-3ep", role="triage_test"),
            folder(tmp_path, "20261103_e1_tgran0", "e1-sft-granite4-1b", role="triage_test"),
            folder(tmp_path, "20261103_e1_tqwen0", "e1-sft-qwen35-2b", role="triage_test")]


def fake_values(monkeypatch, accuracy):
    """Per-item triage correctness by folder name; core_qa folders get a fixed task success."""
    def values(folder, never_say, cache):
        if folder.role == "triage_test":
            return {"triage_accuracy": {f"t{i}": v for i, v in enumerate(accuracy[folder.name])}}
        return {"task_success": {"a": 1.0, "b": 0.0}, "must_include_coverage": {"a": 0.5, "b": 0.5},
                "triage_accuracy": {"a": 1.0, "b": 1.0}}
    monkeypatch.setattr(e1_report, "item_values", values)


# ------------------------------------------------------------------------------------- slots and refusals
def test_each_folder_gets_its_slot(tmp_path, core):
    folders = e1_report.read_folders(core + triage_folders(tmp_path))
    assert ("core_qa", "e1-b1") in folders and ("triage_test", "e1-sft-qwen35-2b") in folders and len(folders) == 8


@pytest.mark.parametrize("make, message", [
    (lambda p: folder(p, "x", "e1-sft-3ep", experiment="e6"), "not e1"),
    (lambda p: folder(p, "x", "e1-sft-lfm3-1.7b"), "this report knows"),
    (lambda p: folder(p, "x", "e1-sft-3ep", role="harmless"), "E1 reads core_qa and triage_test"),
    (lambda p: folder(p, "x", "e1-sft-3ep", metrics=False), "score it first"),
    (lambda p: folder(p, "x", "e1-sft-3ep", paired=None), "no paired block"),
])
def test_folders_e1_cant_use_are_refused(tmp_path, make, message):
    with pytest.raises(ScoreError, match=message):
        e1_report.read_folders([make(tmp_path)])


def test_two_folders_for_one_slot_are_refused(tmp_path):
    with pytest.raises(ScoreError, match="two run folders for e1-sft-3ep on core_qa"):
        e1_report.read_folders([folder(tmp_path, "a", "e1-sft-3ep"), folder(tmp_path, "b", "e1-sft-3ep")])


def test_a_row_scored_against_another_baseline_is_refused(tmp_path):
    runs = [folder(tmp_path, B1, "e1-b1"), folder(tmp_path, "c", "e1-sft-3ep", baseline="20261101_e1_aeb8d7-2")]
    with pytest.raises(ScoreError, match="scored against 20261101_e1_aeb8d7-2, not against B1"):
        e1_report.read_folders(runs)


# ------------------------------------------------------------------------------------- row 144's tie-break
def test_no_base_beats_the_default_so_it_stays(tmp_path, monkeypatch):
    fake_values(monkeypatch, {"20261102_e1_t3ep00": [1, 1, 0, 0], "20261103_e1_tgran0": [1, 0, 1, 0],
                              "20261103_e1_tqwen0": [1, 1, 0, 0]})
    result = e1_report.tie_break(e1_report.read_folders(triage_folders(tmp_path)), (), {})
    assert result["winners"] == [] and "e1-sft-3ep (Qwen3-1.7B) stays" in result["decision"]


def test_a_lower_limit_of_exactly_zero_is_not_a_win(tmp_path, monkeypatch):
    # granite is right on one more item than e1-sft-3ep and never worse, so every resample's difference is >= 0
    fake_values(monkeypatch, {"20261102_e1_t3ep00": [1, 1, 1, 0], "20261103_e1_tgran0": [1, 1, 1, 1],
                              "20261103_e1_tqwen0": [1, 1, 1, 0]})
    result = e1_report.tie_break(e1_report.read_folders(triage_folders(tmp_path)), (), {})
    assert result["diffs"]["e1-sft-granite4-1b"]["ci95"][0] == 0.0 and result["winners"] == []


def test_one_base_beats_the_default_and_replaces_it(tmp_path, monkeypatch):
    fake_values(monkeypatch, {"20261102_e1_t3ep00": [0] * 20, "20261103_e1_tgran0": [0] * 20,
                              "20261103_e1_tqwen0": [1] * 20})
    result = e1_report.tie_break(e1_report.read_folders(triage_folders(tmp_path)), (), {})
    assert result["winners"] == ["e1-sft-qwen35-2b"] and "replaces it" in result["decision"]
    assert result["rows"]["e1-sft-qwen35-2b"]["k"] == 20


def test_two_winners_that_tie_each_other_need_a_new_row(tmp_path, monkeypatch):
    fake_values(monkeypatch, {"20261102_e1_t3ep00": [0] * 20, "20261103_e1_tgran0": [1] * 20,
                              "20261103_e1_tqwen0": [1] * 20})
    result = e1_report.tie_break(e1_report.read_folders(triage_folders(tmp_path)), (), {})
    assert len(result["winners"]) == 2 and "needs a new row" in result["decision"]


def test_without_the_default_the_tie_break_cant_be_decided(tmp_path, monkeypatch):
    fake_values(monkeypatch, {"20261103_e1_tgran0": [1, 0]})
    result = e1_report.tie_break(e1_report.read_folders(triage_folders(tmp_path)[1:2]), (), {})
    assert "can't be decided" in result["decision"]


# ------------------------------------------------------------------------------------- the report
def test_the_report_has_the_table_verdicts_and_base_choice(tmp_path, core, monkeypatch):
    fake_values(monkeypatch, {"20261102_e1_t3ep00": [0] * 20, "20261103_e1_tgran0": [0] * 20,
                              "20261103_e1_tqwen0": [1] * 20})
    text = e1_report.render(e1_report.read_folders(core + triage_folders(tmp_path)), EVAL_CONFIG)
    assert "## Table E1" in text and "Correctness" not in text           # row 148: no judge columns
    assert "| Qwen3-1.7B | B0 base + plain prompt | 46.5% [42.0%, 51.1%] |" in text
    assert "| Qwen3-1.7B | SFT-LoRA r=16, 2 epochs (reported, not competing: row 98) | not run |" in text
    assert "| +50.0 [+40.0, +60.0] (n = 117) |" in text and "| keep |" in text and "| do not keep |" in text
    assert "meets it" in text                                             # the 95% schema target
    assert "**Decision:** e1-sft-qwen35-2b (Qwen3.5-2B) beats e1-sft-3ep and replaces it." in text
    assert "`e1-qwen3-4b`" in text and "20261101_e1_6c3c52" in text       # old-search rows named, not tabled
    assert "| e1-sft-qwen35-2b | triage_test | 20261103_e1_tqwen0 | RTX 3090 | steps |" in text


def test_the_command_writes_the_same_bytes_twice(tmp_path, core, monkeypatch):
    fake_values(monkeypatch, {"20261102_e1_t3ep00": [1, 0], "20261103_e1_tgran0": [1, 0], "20261103_e1_tqwen0": [1, 0]})
    config = tmp_path / "eval_e1.yaml"
    config.write_text(yaml.safe_dump(EVAL_CONFIG), encoding="utf-8")
    paths = [str(p) for p in core + triage_folders(tmp_path)]
    first, second = tmp_path / "one.md", tmp_path / "two.md"
    assert e1_report.main([*paths, "--eval-config", str(config), "--out", str(first)]) == 0
    assert e1_report.main([*paths, "--eval-config", str(config), "--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes() and b"\r\n" not in first.read_bytes()


def test_an_unusable_folder_stops_with_one_sentence(tmp_path, capsys):
    bad = folder(tmp_path, "x", "e1-sft-3ep", metrics=False)
    assert e1_report.main([str(bad), "--eval-config", str(tmp_path / "missing.yaml")]) == 2
    assert capsys.readouterr().err.startswith("Error: ")
