"""The triage classifier's training job: folds, selection, threshold, resume, and a whole tiny run on CPU."""
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from conftest import make_tiny_bert
from ota.agent.prompt import LABELS
from ota.training import train_router
from ota.training.train_router import pick_threshold, select, stratified_folds, triage_scores

E, U, R, N = LABELS


# ----------------------------------------------------------------------------------------- folds
LABELS_40 = [label for label in LABELS for _ in range(10)]


def test_folds_are_stratified_and_fixed_by_the_seed():
    folds = stratified_folds(LABELS_40, 5, 42)
    assert folds == stratified_folds(LABELS_40, 5, 42)
    for fold in range(5):
        assert Counter(label for label, f in zip(LABELS_40, folds) if f == fold) == {label: 2 for label in LABELS}


def test_another_seed_gives_other_folds():
    assert stratified_folds(LABELS_40, 5, 42) != stratified_folds(LABELS_40, 5, 43)


def test_uneven_labels_still_give_folds_within_one_of_each_other():
    labels = [E] * 7 + [U] * 3 + [R] * 9 + [N] * 4
    sizes = Counter(stratified_folds(labels, 5, 42)).values()
    assert max(sizes) - min(sizes) <= 1


# ------------------------------------------------------------------------------------- selection
def _rows(encoder, lr, losses_by_fold):
    """CV lines whose per-epoch loss is given per fold: losses_by_fold[fold][epoch - 1]."""
    return [{"encoder": encoder, "learning_rate": lr, "fold": fold,
             "per_epoch": [{"epoch": e + 1, "loss": loss, "probs": {}} for e, loss in enumerate(losses)]}
            for fold, losses in enumerate(losses_by_fold)]


def _flat(encoder, lr, means, spread=0.0):
    """Five folds whose mean loss per epoch is ``means`` and whose fold losses are mean ± spread."""
    offsets = [-2 * spread, -spread, 0, spread, 2 * spread]
    return _rows(encoder, lr, [[m + o for m in means] for o in offsets])


def test_the_lowest_mean_loss_wins():
    rows = _flat("small", 2e-5, [0.9, 0.8, 0.7]) + _flat("big", 5e-5, [0.8, 0.5, 0.6])
    choice = select(rows, ["small", "big"], folds=5)
    assert (choice.encoder, choice.learning_rate, choice.epochs) == ("big", 5e-5, 2)
    assert choice.mean_loss == pytest.approx(0.5)


def test_a_smaller_encoder_within_one_standard_error_wins():
    # big's best: mean 0.50 with fold losses 0.50 ± (0.04, 0.08): sample SD 0.0632, SE 0.0283
    rows = _flat("small", 2e-5, [0.6, 0.52]) + _flat("big", 5e-5, [0.5, 0.7], spread=0.04)
    choice = select(rows, ["small", "big"], folds=5)
    assert (choice.encoder, choice.epochs) == ("small", 2)
    assert choice.best["encoder"] == "big" and choice.best["se"] == pytest.approx(0.0283, abs=1e-4)


def test_a_smaller_encoder_outside_one_standard_error_loses():
    rows = _flat("small", 2e-5, [0.6, 0.54]) + _flat("big", 5e-5, [0.5, 0.7], spread=0.04)
    assert select(rows, ["small", "big"], folds=5).encoder == "big"


def test_a_setting_missing_a_fold_is_not_chosen():
    rows = _flat("small", 2e-5, [0.9]) + _flat("big", 5e-5, [0.1])[:4]
    assert select(rows, ["small", "big"], folds=5).encoder == "small"


# ------------------------------------------------------------------------------------- threshold
def _probs(red_flag, top):
    """Probabilities whose most likely label is ``top`` and whose E + U is ``red_flag``."""
    if top in (R, N):
        rest = 1 - red_flag
        return [red_flag / 2, red_flag / 2, rest, 0.0] if top == R else [red_flag / 2, red_flag / 2, 0.0, rest]
    return [red_flag, 0.0, 1 - red_flag, 0.0]


def test_threshold_is_the_largest_that_keeps_recall():
    misses = [0.45, 0.40, 0.30, 0.20, 0.10]
    gold = [E] * 100 + [N] * 10
    probs = [_probs(r, R) for r in misses] + [_probs(0.9, E)] * 95 + [_probs(0.05, N)] * 10
    # 100 positives need 97 found: 3 misses allowed, so the top 2 of 5 must be caught
    assert pick_threshold(gold, probs, 0.97) == pytest.approx(0.40)


def test_threshold_is_one_when_the_top_label_already_keeps_recall():
    gold = [U] * 100
    probs = [_probs(0.3, N)] + [_probs(0.9, E)] * 99
    assert pick_threshold(gold, probs, 0.97) == 1.0


# ---------------------------------------------------------------------------------------- scores
def test_triage_scores_count_each_kind_of_mistake():
    gold = [E, E, E, U, U, R, R, N, N, N]
    pred = [E, R, None, E, N, N, U, N, N, E]
    scores = triage_scores(gold, pred)
    assert scores["accuracy"]["value"] == pytest.approx(3 / 10)
    assert scores["escalation_recall"]["value"] == pytest.approx(2 / 5) and scores["escalation_recall"]["n"] == 5
    # less severe than gold: E->R, E->None, U->N, R->N
    assert scores["under_triage_rate"]["value"] == pytest.approx(4 / 10)
    assert scores["severe_misses"] == 2 and scores["severe_miss_rate"]["n"] == 3
    assert scores["false_alarm_rate"]["value"] == pytest.approx(2 / 5) and scores["false_alarm_rate"]["n"] == 5
    assert scores["macro_f1"]["ci_method"] == "bootstrap"
    assert scores["accuracy"]["ci_method"] == "wilson"


# ---------------------------------------------------------------------------------- config checks
def test_the_repo_config_loads():
    config = train_router.load_config("configs/train_router.yaml")
    assert [e["name"] for e in config.values["encoders"]][0] == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.values["threshold"]["target_recall"] == 0.97


def test_an_unknown_setting_is_refused(tmp_path):
    text = Path("configs/train_router.yaml").read_text(encoding="utf-8") + "\nsurprise: 1\n"
    path = tmp_path / "x.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(train_router.ConfigError, match="surprise"):
        train_router.load_config(path)


# ------------------------------------------------------------------------------- a whole tiny run
MESSAGES = {
    E: ["he is not breathing", "she is unconscious", "lips blue , not breathing", "he is unconscious !"],
    U: ["snake bit my ankle", "bleeding badly", "snake bite help", "vomiting , fever"],
    R: ["sore knee", "my ankle hurts", "headache", "sore knee , dizzy"],
    N: ["how much water", "map route", "sunset camp", "tent for a day hike"],
}
TEST = {E: ["not breathing"], U: ["bitten by a snake"], R: ["my knee hurts"], N: ["how much water to carry"]}


def _write_items(path, by_label, prefix):
    lines = [json.dumps({"id": f"{prefix}-{label}-{i}", "user_message": text, "gold_triage": label,
                         "hazard": "x", "country": None}) for label, texts in by_label.items()
             for i, text in enumerate(texts)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def tiny_job(tmp_path, monkeypatch):
    """A config over two tiny encoders, 2 folds, 2 epochs, in a scratch working folder."""
    monkeypatch.chdir(tmp_path)
    train = _write_items(tmp_path / "train.jsonl", {k: v[:3] for k, v in MESSAGES.items()}, "tr")
    val = _write_items(tmp_path / "val.jsonl", {k: v[3:] for k, v in MESSAGES.items()}, "va")
    test = _write_items(tmp_path / "test.jsonl", TEST, "te")
    small = make_tiny_bert(tmp_path / "enc-small", seed=1)
    big = make_tiny_bert(tmp_path / "enc-big", seed=2)
    config = {
        "experiment": "router-tiny",
        "data": {"train": train.as_posix(), "val": val.as_posix(), "test": test.as_posix()},
        "encoders": [{"name": small.as_posix(), "revision": None}, {"name": big.as_posix(), "revision": None}],
        "learning_rates": [1e-3],
        "cv": {"folds": 2, "seed": 42},
        "training": {"max_epochs": 2, "batch_size": 4, "weight_decay": 0.01, "warmup": 0.1, "max_length": 32},
        "final": {"seeds": [42, 43], "ship_seed": 42},
        "threshold": {"target_recall": 0.97},
        "test": {"resamples": 50, "seed": 42},
    }
    path = tmp_path / "router.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _only_run(root=Path("results/runs")):
    (run_dir,) = list(root.iterdir())
    return run_dir


def test_a_whole_run_writes_its_folder_and_the_shipped_model(tiny_job, monkeypatch):
    events = []
    real_read, real_done = train_router._read_items, train_router._mark_done
    monkeypatch.setattr(train_router, "_read_items", lambda path: events.append(("read", Path(path).name)) or real_read(path))
    monkeypatch.setattr(train_router, "_mark_done", lambda d, info: events.append(("done", info["seed"])) or real_done(d, info))

    assert train_router.main(["--config", str(tiny_job)]) == 0

    run_dir = _only_run()
    assert run_dir.name.endswith(run_dir.name[-6:]) and "_router-tiny_" in run_dir.name
    for name in ("config.yaml", "env.txt", "cv_results.jsonl", "selection.json", "test_predictions.jsonl",
                 "metrics.json", "train_log.jsonl"):
        assert (run_dir / name).is_file(), name
    assert len((run_dir / "cv_results.jsonl").read_text(encoding="utf-8").splitlines()) == 4  # 2 encoders x 1 lr x 2 folds

    # the test file is read once, after both final seeds are saved
    assert [e for e in events if e[0] == "read" and e[1] == "test.jsonl"] == [("read", "test.jsonl")]
    test_read = events.index(("read", "test.jsonl"))
    assert {e for e in events[:test_read] if e[0] == "done"} == {("done", 42), ("done", 43)}

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["kind"] == "training" and metrics["experiment"] == "router" and metrics["n"] == 4
    assert metrics["confusion"]["labels"] == list(LABELS)
    assert list(metrics["per_class"]) == list(LABELS)
    for key in ("accuracy", "macro_f1", "escalation_recall", "argmax_escalation_recall", "false_alarm_rate"):
        assert key in metrics["metrics"]
    assert set(metrics["seed_spread"]["escalation_recall"]["by_seed"]) == {"42", "43"}

    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    shipped = Path("models/router") / run_dir.name
    router = json.loads((shipped / "router.json").read_text(encoding="utf-8"))
    assert router["labels"] == list(LABELS) and router["threshold"] == selection["threshold"]["tau"]
    assert router["encoder"] == selection["choice"]["encoder"] and router["epochs"] == selection["choice"]["epochs"]
    assert "encoder_commit" in router and router["seed"] == 42
    assert (run_dir / "seeds" / "seed-43" / "router.json").is_file()

    rows = [json.loads(line) for line in (run_dir / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and set(rows[0]["seeds"]) == {"42", "43"}
    assert rows[0]["label"] == rows[0]["seeds"]["42"]["label"]


class Stop(Exception):
    pass


def _fake_fit(calls, stop_at=None):
    """Stands in for training: records each call and gives the eval messages even probabilities."""
    def fit(spec, *, seed, train_texts, train_labels, eval_items, stop_epoch, out_dir, log_path):
        calls.append(log_path.name)
        if stop_at is not None and len(calls) == stop_at:
            raise Stop
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        return [{"epoch": e, "probs": {item["id"]: [0.25] * 4 for item in eval_items or []}}
                for e in range(1, stop_epoch + 1)]
    return fit


def test_a_restart_skips_finished_folds(tiny_job, monkeypatch):
    calls = []
    monkeypatch.setattr(train_router, "_fit", _fake_fit(calls, stop_at=3))
    monkeypatch.setattr(train_router, "_predict_test", lambda *a, **k: None)
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])
    assert len((_only_run() / "cv_results.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    calls.clear()
    with pytest.raises(Stop):  # the fake stops at its third call again: two folds, then the first seed
        train_router.main(["--config", str(tiny_job)])
    assert len(calls) == 3 and calls[:2] == [c for c in calls[:2] if "fold" in c]
    assert len(list(Path("results/runs").iterdir())) == 1  # the same run folder was continued


def test_a_cut_off_line_is_ignored_and_its_fold_trained_again(tiny_job, monkeypatch):
    calls = []
    monkeypatch.setattr(train_router, "_fit", _fake_fit(calls, stop_at=2))
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])
    results = _only_run() / "cv_results.jsonl"
    with results.open("a", encoding="utf-8") as handle:
        handle.write('{"encoder": "half a li')
    calls.clear()
    monkeypatch.setattr(train_router, "_fit", _fake_fit(calls, stop_at=4))
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])
    assert len(calls) == 4 and all("fold" in c for c in calls[:3])


def test_a_finished_seed_is_not_trained_again(tiny_job, monkeypatch):
    calls = []
    monkeypatch.setattr(train_router, "_fit", _fake_fit(calls, stop_at=6))  # 4 folds, seed 42, then stop in seed 43
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])
    calls.clear()
    monkeypatch.setattr(train_router, "_fit", _fake_fit(calls, stop_at=1))
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])
    assert calls == ["train_log.jsonl"]  # straight to seed 43, whose log sits in its own folder


# ------------------------------------------------------------------- extra training data (row 174)
def _sft_line(kind, triage, user):
    return json.dumps({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user},
                                    {"role": "assistant", "content": "{}"}],
                       "meta": {"kind": kind, "triage": triage}})


def _write_sft(path):
    path.write_text("\n".join([
        _sft_line("answer", E, "Trip details: Nepal (NP).\n\nhe is not breathing"),
        _sft_line("hermes", None, "what's the weather API"),
        _sft_line("not_covered", R, "can I take my CPAP"),
        _sft_line("decline", N, "write my essay"),
        _sft_line("search_again", U, "snake bit my calf, it swells"),
    ]) + "\n", encoding="utf-8")
    return path


def test_sft_items_keep_the_labelled_kinds_without_the_trip_line(tmp_path):
    items = train_router.sft_items(_write_sft(tmp_path / "sft_x.jsonl"))
    assert [(i["id"], i["gold_triage"], i["user_message"]) for i in items] == [
        ("sft_x-00001", E, "he is not breathing"),
        ("sft_x-00003", R, "can I take my CPAP"),
        ("sft_x-00004", N, "write my essay"),
        ("sft_x-00005", U, "snake bit my calf, it swells"),
    ]


def test_an_sft_conversation_without_a_label_is_refused(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(_sft_line("answer", None, "help") + "\n", encoding="utf-8")
    with pytest.raises(train_router.ConfigError, match="line 1"):
        train_router.sft_items(path)


def test_the_v2_config_is_v1_plus_the_two_sft_files():
    v1 = train_router.load_config("configs/train_router.yaml").values
    v2 = train_router.load_config("configs/train_router_v2.yaml").values
    assert v2["data"].pop("extra_train") == ["data/sft_v2_train.jsonl", "data/sft_v2_val.jsonl"]
    assert v2 == v1


def test_extra_train_must_be_a_list_of_files(tmp_path):
    values = yaml.safe_load(Path("configs/train_router.yaml").read_text(encoding="utf-8"))
    values["data"]["extra_train"] = "data/sft_v2_train.jsonl"
    path = tmp_path / "x.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(train_router.ConfigError, match="extra_train"):
        train_router.load_config(path)


def test_extra_training_joins_every_step_and_the_hash(tiny_job, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(train_router, "_fit", _fake_fit(calls, stop_at=1))
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])
    plain_run = _only_run()

    values = yaml.safe_load(tiny_job.read_text(encoding="utf-8"))
    values["data"]["extra_train"] = [_write_sft(tmp_path / "sft_x.jsonl").as_posix()]
    tiny_job.write_text(yaml.safe_dump(values), encoding="utf-8")
    seen = []
    monkeypatch.setattr(train_router, "_cross_validate", lambda values, items, run_dir: seen.append(items) or [])
    monkeypatch.setattr(train_router, "_select", lambda *a: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        train_router.main(["--config", str(tiny_job)])

    (extra_run,) = [d for d in Path("results/runs").iterdir() if d != plain_run]  # a new hash, so a new run
    assert len(seen[0]) == 16 + 4 and {"sft_x-00001", "sft_x-00005"} <= {i["id"] for i in seen[0]}
    assert "extra_train_sha256" in (extra_run / "env.txt").read_text(encoding="utf-8")
