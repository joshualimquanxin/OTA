"""E3's report on small run folders: quality and timing slots, refusals, the decision in each case, the Pareto view,
the greedy-answer check, a resumed run's split, the chart, and the same bytes on a second run."""
import json

import pytest
import yaml

from ota.eval import e3_report
from ota.eval.score import ScoreError

PHONE = ["core-0004", "core-0005"]
CONFIG = {"experiment": "E3", "baseline": "f16", "margins": {"must_include_coverage": 0.05, "unsafe_rate": 0.01},
          "budgets": {"latency_p95_s": 60.0}, "phone_items": PHONE}
F16 = "20261105_e3_f16000"
SIZES = {"f16": 3_447_349_056, "q8_0": 1_834_426_176, "q4_k_m": 1_107_408_704}


def rate(value, low, high, n=4):
    return {"value": value, "ci95": [low, high], "n": n, "ci_method": "wilson"}


def diff(d, low, high):
    return {"diff": d, "ci95": [low, high], "n": 4, "method": "paired bootstrap"}


def row(item_id, latency, *, answer="A", ttft=0.5, tok_s=10.0):
    return {"item_id": item_id, "answer": {"steps": [answer]}, "latency_s": latency, "ttft_s": ttft,
            "gen_tokens_per_s": tok_s}


def folder(tmp_path, name, level, *, timing=False, coverage=(0.0, 0.0), metrics=True, baseline=F16, latency=20.0,
           answer="A", peak=None, done=None, experiment="e3"):
    """A run folder; ``coverage`` is the paired difference against f16 and the lower end of its interval."""
    run = tmp_path / name
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"experiment": experiment, "variant_name": f"e3-{level}"}),
                                     encoding="utf-8")
    ids = PHONE if timing else ["core-0001", "core-0002", "core-0004", "core-0005"]
    rows = [row(i, latency + n, answer=answer) for n, i in enumerate(ids)]
    (run / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (run / "env.txt").write_text(f"machine: JoshuaLim\nollama_model: ota-{level}\n", encoding="utf-8")
    if peak is not None:
        (run / "peak_ram.json").write_text(json.dumps({"peak_ram_bytes": peak}), encoding="utf-8")
    if done is not None:
        (run / "generation_done.json").write_text(json.dumps(done), encoding="utf-8")
    if metrics and not timing:
        data = {"experiment": "E3", "n": 4, "metrics": {"must_include_coverage": rate(0.46 + coverage[0], 0.41, 0.51),
                                                         "unsafe_rate": rate(0.0, 0.0, 0.3)}}
        if level != "f16":
            data["paired_vs_baseline"] = {"baseline": baseline, "metrics": {
                "must_include_coverage": diff(coverage[0], coverage[1], 0.03), "unsafe_rate": diff(0.0, 0.0, 0.0)}}
        (run / "metrics.json").write_text(json.dumps(data), encoding="utf-8")
    return run


@pytest.fixture
def models(tmp_path):
    """A models folder with tiny GGUF stand-ins; tests that need the real sizes set them with sized()."""
    directory = tmp_path / "models"
    directory.mkdir()
    for level in SIZES:
        (directory / f"ota-{level}.gguf").write_bytes(b"GGUF")
    return directory


def sized(levels):
    for level, size in SIZES.items():
        levels[level].size_bytes = size
    return levels


def runs(tmp_path, q8=(-0.008, -0.042), q4=(-0.074, -0.128), q4_timing="t4", q4_answer="A"):
    return [folder(tmp_path, F16, "f16"), folder(tmp_path, "q8", "q8_0", coverage=q8),
            folder(tmp_path, "q4", "q4_k_m", coverage=q4),
            folder(tmp_path, "t16", "f16", timing=True, latency=40.0, peak=4_100_000_000),
            folder(tmp_path, "t8", "q8_0", timing=True, latency=25.0, peak=2_700_000_000),
            folder(tmp_path, q4_timing, "q4_k_m", timing=True, latency=18.0, peak=2_066_000_000, answer=q4_answer)]


def test_quality_and_timing_folders_get_their_slots(tmp_path, models):
    levels = e3_report.read_levels(runs(tmp_path), PHONE, models)
    assert levels["q8_0"].quality.run_dir.name == "q8" and levels["q8_0"].timing.run_dir.name == "t8"
    assert levels["f16"].size_bytes == 4 and levels["q4_k_m"].peak_ram["peak_ram_bytes"] == 2_066_000_000


@pytest.mark.parametrize("make, message", [
    (lambda p: folder(p, "x", "q8_0", experiment="e1"), "not e3"),
    (lambda p: folder(p, "x", "q3_k_m"), "E3's are"),
    (lambda p: folder(p, "x", "q8_0", metrics=False), "score it first"),
])
def test_folders_e3_cant_use_are_refused(tmp_path, make, message):
    with pytest.raises(ScoreError, match=message):
        e3_report.read_levels([make(tmp_path)], PHONE, None)


def test_a_level_scored_against_another_baseline_is_refused(tmp_path):
    folders = [folder(tmp_path, F16, "f16"), folder(tmp_path, "q8", "q8_0", baseline="20261105_e3_a0c614-2")]
    with pytest.raises(ScoreError, match="not against f16's"):
        e3_report.read_levels(folders, PHONE, None)


def test_two_timing_folders_for_one_level_are_refused(tmp_path):
    folders = [folder(tmp_path, "a", "q8_0", timing=True), folder(tmp_path, "b", "q8_0", timing=True)]
    with pytest.raises(ScoreError, match="two timing folders for q8_0"):
        e3_report.read_levels(folders, PHONE, None)


@pytest.mark.parametrize("q8, q4, decision", [
    ((-0.008, -0.042), (-0.074, -0.128), "Ship q8_0: the smallest level that is non-inferior to f16; q4_k_m is smaller"),
    ((-0.008, -0.042), (-0.01, -0.04), "Ship q4_k_m: the smallest level that is non-inferior to f16"),
    ((-0.08, -0.12), (-0.074, -0.128), "Ship f16: the smallest level that is non-inferior to f16; q4_k_m, q8_0 are"),
])
def test_the_smallest_non_inferior_level_ships(tmp_path, models, q8, q4, decision):
    levels = sized(e3_report.read_levels(runs(tmp_path, q8, q4), PHONE, models))
    assert e3_report.decide(levels, CONFIG).startswith(decision)


def test_without_an_f16_quality_run_nothing_is_decided(tmp_path):
    levels = e3_report.read_levels([folder(tmp_path, "q8", "q8_0")], PHONE, None)
    assert e3_report.decide(levels, CONFIG).startswith("Can't be decided")


def test_pareto_names_who_beats_whom(tmp_path, models):
    levels = sized(e3_report.read_levels(runs(tmp_path), PHONE, models))
    assert e3_report.pareto(levels) == {"f16": [], "q8_0": [], "q4_k_m": []}     # each is best on something
    levels["q8_0"].metrics["metrics"]["must_include_coverage"]["value"] = 0.47      # now q8_0 beats f16 on all three
    assert e3_report.pareto(levels)["f16"] == ["q8_0"]


def test_a_resumed_run_is_split_at_the_restart(tmp_path):
    run = folder(tmp_path, "q8", "q8_0", done={"items": 4, "answered_now": 1, "resumed": True})
    split = e3_report.resumed_split(e3_report.load_run(run))
    assert split["before"]["n"] == 3 and split["after"]["n"] == 1 and split["first_after"][0] == "core-0005"
    assert e3_report.resumed_split(e3_report.load_run(folder(tmp_path, "f", "f16", done={"resumed": False}))) is None


def test_the_report_has_the_table_check_and_chart(tmp_path, models):
    levels = sized(e3_report.read_levels(runs(tmp_path, q4_answer="B"), PHONE, models))
    text = e3_report.render(levels, CONFIG, "the test laptop", "e3_pareto.svg")
    assert "## Table E3 (hardware: the test laptop)" in text
    assert "| q4_k_m | 1.11 | 2.07 | 0.50 | 10.0 | 18.5 / 18.9 |" in text      # p95 of 18 and 19 s is 18.95
    assert "**Ship q8_0" in text and "| q8_0 | -0.8 [-4.2, +3.0] (n = 4) |" in text
    assert "0 of the timing run's 2 answers are identical" in text and "2 of the timing run's 2" in text
    assert "inside" in text and "![E3 Pareto chart](e3_pareto.svg)" in text
    chart = e3_report.svg(levels)
    assert chart.startswith("<svg") and chart.count("<circle") == 6


def test_the_command_writes_the_same_bytes_twice(tmp_path, models):
    config = tmp_path / "eval_e3.yaml"
    config.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    paths = [str(p) for p in runs(tmp_path)]
    outputs = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        out, chart = tmp_path / name / "e3_summary.md", tmp_path / name / "e3_pareto.svg"
        assert e3_report.main([*paths, "--eval-config", str(config), "--models-dir", str(models), "--out", str(out),
                               "--svg", str(chart)]) == 0
        outputs.append((out.read_bytes(), chart.read_bytes()))
    assert outputs[0] == outputs[1] and b"\r\n" not in outputs[0][0] and b"](e3_pareto.svg)" in outputs[0][0]
