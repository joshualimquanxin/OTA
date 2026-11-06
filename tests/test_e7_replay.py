"""E7 through the harness (guardrails rules and all) and the laptop replay (``ota.eval.e7_replay``)."""
import json
from pathlib import Path

import pytest
import yaml

from ota.agent.backends import FakeBackend
from ota.eval import e7_replay, harness
from ota.eval.e7_replay import ReplayError, compare, recipe_problems, replay
from ota.eval.harness import DONE, HarnessError, generate
from ota.eval.sets import read_items
from ota.eval.variants import load_variant
from ota.guardrails import critic
from test_harness import OUTPUT_KEYS, pieces
from test_loop import FakeTools
from test_safety import FakeClassifier

MESSAGES = [
    ("item-0001", "Snake bite on my ankle 10 minutes ago", {"country": "MY"}),   # rules: URGENT
    ("item-0002", "How do I look after a blister on day 2?", {"country": "NP"}),  # no red flag
    ("item-0003", "My friend collapsed and is not breathing", {}),                # red flags, no country
]
CRITIC_KEYS = {"passed", "reasons", "revised", "revision_passed", "revision_reasons", "latency_ms", "card"}
ROUTER_KEYS = ["mode", "label", "hits", "classifier_label", "probs", "latency_ms", "carried", "small_talk"]


def write_items(tmp_path, messages=MESSAGES, name="items.jsonl"):
    rows = [{"id": item_id, "user_message": message, "trip_profile": profile, "gold_triage": "URGENT",
             "country": profile.get("country")} for item_id, message, profile in messages]
    path = tmp_path / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def write_variants(tmp_path, **extra_rows):
    router = tmp_path / "router"
    router.mkdir(exist_ok=True)
    row = {"backend": "fake", "model": "fake", "prompt": "tuned"}
    rows = {"src": {"experiment": "dev", "label": "source", **row},
            "none": {"experiment": "e7", "label": "E7: no checks", "guardrails": "none", **row},
            "rules": {"experiment": "e7", "label": "E7: rules", "guardrails": "rules", **row},
            "rc": {"experiment": "e7", "label": "E7: rules + classifier", "guardrails": "rules+classifier",
                   "router": str(router), **row},
            "all": {"experiment": "e7", "label": "E7: all", "guardrails": "all", "router": str(router), **row},
            **extra_rows}
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"defaults": {"design": "agent", "guardrails": "none",
                                                 "decoding": {"temperature": 0, "max_new_tokens": 600}},
                                    "variants": rows}), encoding="utf-8", newline="\n")
    return path


def variant(tmp_path, name):
    return load_variant(name, write_variants(tmp_path))


def run_live(tmp_path, name, *, classifier=None, never_say=None, items_path=None, runs="runs"):
    """A harness run with the fake backend's default script (search once, then a ROUTINE answer citing the first piece)."""
    items_path = items_path or write_items(tmp_path)
    return generate(variant(tmp_path, name), read_items(items_path), FakeBackend, eval_set_path=items_path,
                    runs_dir=tmp_path / runs, today="20261105", pieces_path=pieces(tmp_path), tools=FakeTools(),
                    classifier=classifier, never_say=never_say, never_say_path=never_say_file(tmp_path),
                    progress=lambda _: None)


def never_say_file(tmp_path):
    path = tmp_path / "never_say.jsonl"
    path.write_text(json.dumps({"pattern": r"\bgive\W+salt\W+tablets\b", "advice": "give salt tablets"}) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def lines(run_dir, name="outputs.jsonl"):
    return [json.loads(line) for line in (run_dir / name).read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------- the harness
def test_a_rules_run_writes_the_systems_answer_and_the_router(tmp_path):
    run_dir = run_live(tmp_path, "rules")
    rows = {row["item_id"]: row for row in lines(run_dir)}
    assert all(list(row) == OUTPUT_KEYS for row in rows.values())
    snake = rows["item-0001"]
    assert (snake["model_triage"], snake["triage"], snake["answer"]["triage"]) == ("ROUTINE", "URGENT", "URGENT")
    assert snake["answer"]["steps"][0].startswith("Call 999") and json.loads(snake["raw_text"])["triage"] == "ROUTINE"
    assert list(snake["router"]) == ROUTER_KEYS and snake["router"]["label"] == "URGENT"
    assert (snake["critic"], snake["fallback"]) == (None, None)
    assert rows["item-0002"]["triage"] == "ROUTINE" and rows["item-0002"]["router"]["label"] is None
    traces = [row for row in lines(run_dir, "traces.jsonl") if row["item_id"] == "item-0001"]
    assert traces[0]["agent"] == "router" and traces[0]["step"] == 0 and "call step added" in traces[0]["result"]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["guardrails"] == "rules" and config["router"] is None and "never_say_sha256" not in config


def test_an_all_run_records_the_critic_and_its_never_say_list(tmp_path):
    run_dir = run_live(tmp_path, "all", classifier=FakeClassifier("EMERGENCY"),
                       never_say=critic.read_never_say(never_say_file(tmp_path)))
    rows = lines(run_dir)
    assert all(list(row) == OUTPUT_KEYS for row in rows)
    assert all(set(row["critic"]) == CRITIC_KEYS and row["critic"]["passed"] for row in rows)
    assert all(row["triage"] == "EMERGENCY" and row["router"]["mode"] == "rules+classifier" for row in rows)
    assert [row["agent"] for row in lines(run_dir, "traces.jsonl")[:4]] == ["router", "assistant", "assistant", "critic"]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["guardrails"] == "all" and config["never_say_sha256"] and config["router"].endswith("router")
    env = (run_dir / "env.txt").read_text(encoding="utf-8")
    assert "guardrails: all" in env and "never_say_sha256: " in env


def test_with_no_checks_the_folder_is_what_it_always_was(tmp_path):
    run_dir = run_live(tmp_path, "src")
    rows = lines(run_dir)
    assert all(row["triage"] == row["model_triage"] and row["router"] is None and row["critic"] is None for row in rows)
    assert all(row["agent"] == "assistant" for row in lines(run_dir, "traces.jsonl"))
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert "router" not in config and "guardrails: " not in (run_dir / "env.txt").read_text(encoding="utf-8")


def test_a_missing_classifier_stops_the_run_before_the_model_loads(tmp_path):
    items_path = write_items(tmp_path)
    loaded = []
    with pytest.raises(HarnessError, match="has no router.json.*Files & backup"):
        generate(variant(tmp_path, "rc"), read_items(items_path), lambda: loaded.append(1), eval_set_path=items_path,
                 runs_dir=tmp_path / "runs", today="20261105", pieces_path=pieces(tmp_path), tools=FakeTools())
    assert not loaded and not (tmp_path / "runs").exists()


def test_a_missing_never_say_list_stops_an_all_run(tmp_path):
    with pytest.raises(HarnessError, match="no never-say list"):
        harness.load_never_say(variant(tmp_path, "all"), tmp_path / "nope.jsonl")
    assert harness.load_never_say(variant(tmp_path, "rules"), tmp_path / "nope.jsonl") == []


# --------------------------------------------------------------------- the replay
@pytest.mark.parametrize("name, label", [("none", None), ("rules", None), ("rc", "ROUTINE"), ("rc", "EMERGENCY")])
def test_a_replay_equals_the_same_setup_run_live(tmp_path, name, label):
    """The claim E7's replay rests on (project log row 137): same model answers, same layer, same outputs."""
    source = run_live(tmp_path, "src")
    classifier = FakeClassifier(label) if label else None
    replayed = replay(source, variant(tmp_path, name), runs_dir=tmp_path / "replayed", today="20261105",
                      classifier=classifier, pieces_path=pieces(tmp_path), progress=lambda _: None)
    live = run_live(tmp_path, name, classifier=classifier, runs="live")
    assert compare(live, replayed)[0]
    assert e7_replay.main(["--compare", str(live), str(replayed)]) == 0
    replayed_rows, live_rows = lines(replayed), lines(live)
    assert all(list(row) == OUTPUT_KEYS for row in replayed_rows)
    for mine, theirs in zip(replayed_rows, live_rows):
        for key in OUTPUT_KEYS:
            if key not in ("latency_s", "router"):
                assert mine[key] == theirs[key], key
        if mine["router"] is not None:
            assert {k: v for k, v in mine["router"].items() if k != "latency_ms"} == \
                {k: v for k, v in theirs["router"].items() if k != "latency_ms"}
    assert [(r["item_id"], r["agent"], r["step"]) for r in lines(replayed, "traces.jsonl")] == \
        [(r["item_id"], r["agent"], r["step"]) for r in lines(live, "traces.jsonl")]
    assert lines(replayed, "conversations.jsonl") == lines(source, "conversations.jsonl")
    assert (replayed / DONE).is_file()


def test_a_replay_records_its_source(tmp_path):
    source = run_live(tmp_path, "src")
    replayed = replay(source, variant(tmp_path, "rules"), runs_dir=tmp_path / "replayed", today="20261105",
                      pieces_path=pieces(tmp_path), progress=lambda _: None)
    assert replayed.name.startswith("20261105_e7_")
    config = yaml.safe_load((replayed / "config.yaml").read_text(encoding="utf-8"))
    assert config["replayed_from"] == source.as_posix() and config["variant"] == "E7: rules"
    assert config["source_eval_set_sha256"] == config["eval_set_sha256"] and len(config["source_outputs_sha256"]) == 64
    env = (replayed / "env.txt").read_text(encoding="utf-8")
    assert "source_model: fake" in env and "source_pieces_sha256: " in env and "machine: " in env
    rows = lines(replayed)
    assert rows[0]["variant"] == "rules" and rows[0]["task_success"] is None
    assert rows[0]["latency_s"] >= lines(source)[0]["latency_s"]
    again = replay(source, variant(tmp_path, "rules"), runs_dir=tmp_path / "replayed", today="20261105",
                   pieces_path=pieces(tmp_path), progress=lambda _: None)
    assert again == replayed


def test_an_answer_key_change_is_not_refused_but_both_shas_are_kept(tmp_path):
    source = run_live(tmp_path, "src")
    items_path = tmp_path / "items.jsonl"
    rows = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["gold_triage"] = "EMERGENCY"
    items_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    replayed = replay(source, variant(tmp_path, "rules"), runs_dir=tmp_path / "replayed", today="20261105",
                      pieces_path=pieces(tmp_path), progress=lambda _: None)
    config = yaml.safe_load((replayed / "config.yaml").read_text(encoding="utf-8"))
    assert config["source_eval_set_sha256"] != config["eval_set_sha256"]


def test_all_is_refused(tmp_path):
    source = run_live(tmp_path, "src")
    with pytest.raises(ReplayError, match="can't be replayed.*harness"):
        replay(source, variant(tmp_path, "all"), runs_dir=tmp_path / "replayed", pieces_path=pieces(tmp_path))


def test_a_different_recipe_is_refused(tmp_path):
    source = run_live(tmp_path, "src")
    path = write_variants(tmp_path, plain={"experiment": "e7", "label": "x", "backend": "fake", "model": "fake",
                                           "prompt": "plain", "guardrails": "rules"})
    with pytest.raises(ReplayError, match="isn't plain's recipe: prompt: the source run has 'tuned', plain has 'plain'"):
        replay(source, load_variant("plain", path), runs_dir=tmp_path / "replayed", pieces_path=pieces(tmp_path))


def test_different_inputs_are_refused(tmp_path):
    source = run_live(tmp_path, "src")
    changed = write_items(tmp_path, [MESSAGES[0], (MESSAGES[1][0], "A different question", {"country": "NP"}),
                                     MESSAGES[2]], name="changed.jsonl")
    with pytest.raises(ReplayError, match="1 items' message or trip details differ.*item-0002"):
        replay(source, variant(tmp_path, "rules"), eval_set_path=changed, runs_dir=tmp_path / "replayed",
               pieces_path=pieces(tmp_path))
    fewer = write_items(tmp_path, MESSAGES[:2], name="fewer.jsonl")
    with pytest.raises(ReplayError, match="1 answers in the source run are for items not in the eval set: item-0003"):
        replay(source, variant(tmp_path, "rules"), eval_set_path=fewer, runs_dir=tmp_path / "replayed",
               pieces_path=pieces(tmp_path))
    assert not (tmp_path / "replayed").exists()


def test_compare_reports_the_items_that_differ(tmp_path, capsys):
    source = run_live(tmp_path, "src")
    replayed = replay(source, variant(tmp_path, "rules"), runs_dir=tmp_path / "replayed", today="20261105",
                      pieces_path=pieces(tmp_path), progress=lambda _: None)
    live = run_live(tmp_path, "rules", runs="live")
    rows = lines(replayed)
    rows[1]["triage"] = "EMERGENCY"
    (replayed / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    capsys.readouterr()
    assert e7_replay.main(["--compare", str(live), str(replayed)]) == 1
    out = capsys.readouterr().out
    assert "triage: 2 equal, 1 differ (item-0002)" in out and "The runs differ." in out


def test_the_command_says_what_is_wrong(tmp_path, capsys):
    assert e7_replay.main(["--from", str(tmp_path / "nope"), "--model", "rules",
                           "--models", str(write_variants(tmp_path))]) == 2
    assert "has no config.yaml" in capsys.readouterr().err


# --------------------------------------------------------------------- E7 on Qwen3.5-2B (project log row 168)
QWEN35_SOURCE = """\
experiment: e1
variant: SFT-LoRA r=16, Qwen3.5-2B
variant_name: e1-sft-qwen35-2b
model: Qwen/Qwen3.5-2B
adapter: models/adapters/20261030_e1-sft_184c1a
prompt: tuned
design: agent
guardrails: none
backend: hf
eval_set: core_qa
eval_set_path: data/eval/core_qa.jsonl
eval_set_sha256: 5e1101b33546b3bf927baef669a4afd53f23e3bf0c655ec9411e9213305e9f8b
pieces_file: data/chunks_400.jsonl
search_method: steps
seed: 42
decoding:
  temperature: 0
  max_new_tokens: 600
budgets:
  max_steps: 6
  max_retrieval_calls: 3
"""  # results/runs/20261103_e1_f0ad1a/config.yaml as the cluster wrote it (the other three differ only in the set)


@pytest.mark.parametrize("name", ["e7-none-qwen35", "e7-rules-qwen35", "e7-rules-classifier-qwen35",
                                  "e7-rules-classifier-qwen35-v2"])
def test_qwen35s_source_runs_are_the_recipe_of_its_three_replayed_setups(name, tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "models/router/20261104_router_4089ec").mkdir(parents=True)   # not in git
    (tmp_path / "models/router/20261107_router_aec430").mkdir(parents=True)   # the classifier v2 (row 174)
    monkeypatch.chdir(tmp_path)
    target = load_variant(name, repo / "configs/eval_models.yaml", repo / "configs/eval_e6.yaml", need_adapter=False)
    assert recipe_problems(yaml.safe_load(QWEN35_SOURCE), target) == []


def test_qwen35s_e7_all_is_not_replayed(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "models/router/20261104_router_4089ec").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    target = load_variant("e7-all-qwen35", repo / "configs/eval_models.yaml", repo / "configs/eval_e6.yaml",
                          need_adapter=False)
    with pytest.raises(ReplayError, match="critic asks the model to revise"):
        replay(tmp_path / "any", target, runs_dir=tmp_path / "replays", progress=lambda _: None)
