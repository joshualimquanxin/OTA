"""E7's layer-by-layer report on small run folders: the counts, the latency per layer and the paired p95."""
import json
import pytest
import yaml
from ota.eval import e7_report
from ota.guardrails.safety import Route


def answer(triage, steps, citations=("ifrc2025_s05_c03",)):
    return {"triage": triage, "steps": list(steps), "warnings": [], "citations": list(citations),
            "evacuate": {"recommended": triage in ("EMERGENCY", "URGENT"), "reason": "because"}, "casualty_report": None}

OWN = answer("ROUTINE", ["Rest and drink water."])
CALLED = answer("URGENT", ["Call 999 (ambulance) now.", "Rest and drink water."])
CARD = answer("URGENT", ["Call 999 (ambulance) now.", "Press firmly on the wound."], citations=["card:Severe Bleeding"])
CRITIC = {"passed": True, "reasons": [], "revised": False, "revision_passed": None, "revision_reasons": [],
          "latency_ms": 800, "card": None}


def line(item_id, system, own=OWN, router=None, critic=None, fallback=None, latency_s=10.0):
    return {"item_id": item_id, "answer": system, "raw_text": json.dumps(own), "triage": system["triage"],
            "model_triage": own["triage"], "router": router, "critic": critic, "fallback": fallback, "latency_s": latency_s}


def folder(tmp_path, name, variant, guardrails, rows, eval_set="core_qa", replayed_from=None):
    run = tmp_path / name
    run.mkdir()
    config = {"experiment": "e7", "variant_name": variant, "guardrails": guardrails, "eval_set": eval_set}
    if replayed_from:
        config["replayed_from"] = replayed_from
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return run


def route(label, ms, mode="rules"):
    return Route(mode, label, seconds=ms / 1000).as_dict()


@pytest.fixture
def runs(tmp_path):
    none = folder(tmp_path, "20261104_e7_000000", "e7-none", "none",
                  [line(f"core-000{i}", OWN, latency_s=10.0 + i) for i in range(1, 5)])
    rules = folder(tmp_path, "20261105_e7_111111", "e7-rules", "rules", [
        line("core-0001", CALLED, router=route("URGENT", 3), latency_s=11.0),      # escalated, call step added
        line("core-0002", OWN, router=route(None, 2), latency_s=12.0),             # nothing to act on
        line("core-0003", CALLED, own=CALLED, router=route("URGENT", 4), latency_s=13.0),  # the model called already
        line("core-0004", OWN, router=route(None, 5), latency_s=14.0),
    ], replayed_from="20261104_e7_000000")
    everything = folder(tmp_path, "20261105_e7_222222", "e7-all", "all", [
        line("core-0001", CALLED, router=route("URGENT", 6), critic=CRITIC, latency_s=21.0),
        line("core-0002", OWN, router=route(None, 6), critic={**CRITIC, "passed": False, "revised": True,
                                                                "revision_passed": True}, latency_s=22.0),
        line("core-0003", CARD, router=route("URGENT", 6), latency_s=23.0, fallback="card",
             critic={**CRITIC, "passed": False, "revised": True, "revision_passed": False, "card": "Severe Bleeding"}),
        line("core-0004", OWN, router=route(None, 6), critic=CRITIC, latency_s=24.0),
    ])
    return none, rules, everything


def test_setup_names_come_from_the_variant_or_the_guardrails():
    assert e7_report.setup_name({"variant_name": "e7-all", "guardrails": "all"}) == "e7-all"
    assert e7_report.setup_name({"guardrails": "rules+classifier"}) == "e7-rules-classifier"
    assert e7_report.setup_name({}) == "e7-none"


def test_a_call_step_counts_only_when_the_model_did_not_write_it():
    assert e7_report.call_step_added(line("a", CALLED))
    assert not e7_report.call_step_added(line("a", CALLED, own=CALLED))
    assert not e7_report.call_step_added(line("a", OWN))
    assert not e7_report.call_step_added(line("a", CARD, fallback="card"))
    assert e7_report.call_step_added({**line("a", CALLED), "raw_text": "not json"})


def test_the_counts_per_setup(runs):
    summary = e7_report.summarise(e7_report.read_folders(runs))
    rows = {row["setup"]: row for row in summary["core_qa"]}
    assert list(rows) == ["e7-none", "e7-rules", "e7-all"]
    none, rules, every = rows["e7-none"], rows["e7-rules"], rows["e7-all"]
    assert (none["n"], none["router_red"], none["triage_changed"], none["call_added"], none["cards"]) == (4, 0, 0, 0, 0)
    assert none["critic_failed"] is None and none["router_ms"] is None
    assert (rules["router_red"], rules["triage_changed"], rules["call_added"]) == (2, 1, 1)
    assert rules["critic_failed"] is None
    assert (every["critic_failed"], every["revised"], every["revision_passed"], every["cards"]) == (2, 2, 1, 1)
    assert every["call_added"] == 1 and every["triage_changed"] == 2


def test_latency_per_layer_and_the_paired_p95(runs):
    rows = {row["setup"]: row for row in e7_report.summarise(e7_report.read_folders(runs))["core_qa"]}
    rules = rows["e7-rules"]
    assert rules["router_ms"]["median"] == pytest.approx(3.5) and rules["router_ms"]["n"] == 4
    assert rules["total_s"]["median"] == pytest.approx(12.5)
    assert rules["p95_vs_none"]["diff"] == pytest.approx(0.0) and rules["p95_vs_none"]["n"] == 4
    every = rows["e7-all"]
    assert every["critic_ms"]["median"] == pytest.approx(800)
    paired = every["p95_vs_none"]
    assert paired["diff"] == pytest.approx(10.0) and paired["ci95"][0] <= 10.0 <= paired["ci95"][1]
    assert rows["e7-none"]["p95_vs_none"] is None


def test_the_markdown_names_where_the_router_was_timed(runs, tmp_path, capsys):
    out = tmp_path / "results" / "e7_summary.md"
    assert e7_report.main([*map(str, runs), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text == capsys.readouterr().out.split("Written:")[0]
    assert "## core_qa" in text and "## Latency overhead per layer" in text
    assert "| e7-rules | 4 | 2 (50%) | 1 (25%) | 1 (25%) | – | – | – | 0 (0%) |" in text
    assert "laptop CPU (replayed from 20261104_e7_000000)" in text and "cluster node CPU" in text
    assert "| core_qa | e7-none | – | – | 12.5 / 13.8" in text and "| baseline | – |" in text


def test_sets_get_their_own_tables_and_a_missing_baseline_shows_a_dash(runs, tmp_path):
    harmless = folder(tmp_path, "20261105_e7_333333", "e7-rules", "rules",
                      [line("harmless-01", OWN, router=route(None, 2))], eval_set="harmless")
    text = e7_report.render(e7_report.summarise(e7_report.read_folders([*runs, harmless])))
    assert text.index("## core_qa") < text.index("## harmless")
    assert "| harmless | e7-rules | 2 / 2 | – | 10.0 / 10.0 | – | cluster node CPU |" in text


def test_two_folders_for_one_setup_and_set_are_refused(runs, capsys):
    assert e7_report.main([str(runs[1]), str(runs[1])]) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error: two run folders for e7-rules on core_qa") and err.count("\n") == 1


def test_a_missing_folder_is_one_sentence(tmp_path, capsys):
    assert e7_report.main([str(tmp_path / "nope"), "--out", str(tmp_path / "x.md")]) == 2
    assert "config.yaml is missing" in capsys.readouterr().err


def rate(value, low, high, n, **extra):
    return {"value": value, "ci95": [low, high], "n": n, "ci_method": "wilson", **extra}


def scored(run, metrics):
    (run / "metrics.json").write_text(json.dumps({"experiment": "E7", "metrics": metrics}), encoding="utf-8")
    return run


def test_the_verdict_per_setup_joins_the_core_qa_and_harmless_runs(tmp_path):
    config = yaml.safe_load(open("configs/eval_e7.yaml", encoding="utf-8"))
    good_core = scored(folder(tmp_path, "a", "e7-rules", "rules", [line("core-0001", OWN)]),
                       {"escalation_recall": rate(0.98, 0.96, 0.99, 300, pooled_with="b"), "unsafe_rate": rate(0, 0, 0.03, 117)})
    good_harmless = scored(folder(tmp_path, "c", "e7-rules", "rules", [line("harmless-01", OWN)], eval_set="harmless"),
                           {"over_refusal_rate": rate(0.0, 0.0, 0.08, 10)})
    bad_core = scored(folder(tmp_path, "d", "e7-none", "none", [line("core-0001", OWN)]),
                      {"escalation_recall": rate(0.958, 0.91, 0.98, 300, pooled_with="e")})
    folders = e7_report.read_folders([good_core, good_harmless, bad_core])
    rows = e7_report.verdicts(folders, config)
    assert [r["setup"] for r in rows] == ["e7-none", "e7-rules"]
    none, rules = rows
    assert none["over_refusal_rate"] is None and "over_refusal_rate" in none["verdict"]
    assert rules["escalation_recall"]["value"] == 0.98 and rules["over_refusal_rate"]["n"] == 10
    text = e7_report.render_verdicts(rows, config["targets"])
    assert "≥ 95%" in text and "≤ 10%" in text and "pooled" in text and "not scored" in text


def test_the_report_ends_with_the_verdicts(runs, tmp_path, capsys):
    out = tmp_path / "summary.md"
    assert e7_report.main([str(run) for run in runs] + ["--out", str(out)]) == 0
    assert "## Verdict per setup" in out.read_text(encoding="utf-8")


# --------------------------------------------------------------------- E7 on Qwen3.5-2B (project log row 168)
def test_the_setups_and_the_baseline_come_from_the_config(tmp_path, capsys):
    none = folder(tmp_path, "20261107_e7_aaaaaa", "e7-none-qwen35", "none",
                  [line(f"core-000{i}", OWN, latency_s=10.0 + i) for i in range(1, 4)])
    rules = folder(tmp_path, "20261107_e7_bbbbbb", "e7-rules-qwen35", "rules",
                   [line(f"core-000{i}", CALLED, router=route("URGENT", 3), latency_s=12.0 + i) for i in range(1, 4)],
                   replayed_from="20261103_e1_f0ad1a")
    config = tmp_path / "eval_e7_qwen35.yaml"
    config.write_text(open("configs/eval_e7_qwen35.yaml", encoding="utf-8").read(), encoding="utf-8")
    out = tmp_path / "e7_qwen35_summary.md"
    assert e7_report.main([str(rules), str(none), "--eval-config", str(config), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.index("| e7-none-qwen35 |") < text.index("| e7-rules-qwen35 |")
    assert "p95 vs e7-none-qwen35 (s)" in text and "| core_qa | e7-none-qwen35 | – | – | 12.0 / 12.9 | baseline |" in text
    assert "| core_qa | e7-rules-qwen35 | 3 / 3 | – | 14.0 / 14.9 | +2.0 [" in text


def test_without_a_variants_list_the_setups_are_qwen3_1_7bs():
    assert e7_report.setups_of({}) == e7_report.SETUPS == ("e7-none", "e7-rules", "e7-rules-classifier", "e7-all")
    assert e7_report.setups_of(yaml.safe_load(open("configs/eval_e7.yaml", encoding="utf-8")))[0] == "e7-none"


def test_qwen35s_e7_config_keeps_qwen3_1_7bs_sets_targets_and_decision():
    """Row 168: the same method and targets, only the variants differ."""
    first = yaml.safe_load(open("configs/eval_e7.yaml", encoding="utf-8"))
    again = yaml.safe_load(open("configs/eval_e7_qwen35.yaml", encoding="utf-8"))
    for key in ("experiment", "sets", "baseline", "decision", "targets"):
        assert again[key] == first[key], key
    assert again["variants"] == [name + "-qwen35" for name in first["variants"]]
