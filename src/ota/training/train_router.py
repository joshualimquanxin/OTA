"""The triage classifier's training job (the console's "Router training"; owner: Joshua).

``python3 -m ota.training.train_router --config configs/train_router.yaml``

Everything the job does was fixed before the first run (project log row 125), in this order:

1. **Cross-validation** on train + val: every encoder × learning rate × fold, up to ``max_epochs`` with the
   fold's loss every epoch. Each fold appends one line to ``cv_results.jsonl`` when it ends, with its loss and
   its out-of-fold probabilities for every epoch.
2. **Selection** (``select``): the setting and epoch count with the lowest mean fold loss, unless a smaller
   encoder's best is within one standard error of it.
3. **Threshold** (``pick_threshold``): from the chosen setting's out-of-fold answers, the largest τ on
   P(EMERGENCY) + P(URGENT) that keeps escalation recall at ``target_recall``. Both go in ``selection.json``.
4. **Final seeds** on all of train + val, with the cross-validation schedule, stopped at the chosen epoch. The
   shipped seed goes to ``models/router/<run>/``, the others to ``<run>/seeds/seed-<n>/``.
5. **Test**, read only now, once: every seed labels it through ``ota.guardrails.classifier`` (the loader the
   phone uses), then ``test_predictions.jsonl`` and, last, ``metrics.json`` (the console's format, with
   ``confusion`` and ``per_class``).

``data.extra_train`` (optional, project log row 174) lists SFT data files whose labelled user messages join
train + val in every step above (``sft_items``); the test file stays the same.

The cluster can stop and requeue the job; run again, it continues the same run folder: a fold or seed already
written is skipped, and one that was cut off is trained again from the start. A fold or seed takes seconds to
minutes, so nothing saves checkpoints.

Run folder: ``results/runs/<YYYYMMDD>_router_<hash>/`` with ``config.yaml``, ``env.txt``, ``cv_results.jsonl``,
``cv_logs/`` (each fold's curves), ``train_log.jsonl`` (the shipped seed's curve), ``selection.json``,
``seeds/``, ``test_predictions.jsonl`` and ``metrics.json``. The hash covers the config and the train, val and
extra training files, not the test file, which isn't opened until step 5.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import yaml

from ota import runs
from ota.agent.prompt import LABELS
from ota.guardrails.classifier import LOWER, ROUTER_FILE, apply_threshold

MODELS_DIR = Path("models/router")
CV_RESULTS = "cv_results.jsonl"
RED = ("EMERGENCY", "URGENT")
SEVERITY = {label: rank for rank, label in enumerate(LABELS)}  # 0 is the most severe
REQUIRED = {
    "experiment": str, "data": dict, "encoders": list, "learning_rates": list, "cv": dict, "training": dict,
    "final": dict, "threshold": dict, "test": dict,
}
REQUIRED_INSIDE = {
    "data": ("train", "val", "test"), "cv": ("folds", "seed"),
    "training": ("max_epochs", "batch_size", "weight_decay", "warmup", "max_length"),
    "final": ("seeds", "ship_seed"), "threshold": ("target_recall",), "test": ("resamples", "seed"),
}
OPTIONAL_INSIDE = {"data": ("extra_train",)}
# The SFT conversations whose user message carries a label the generator's blind label check agreed with
# (make_sft_data's label check); hermes and when2call conversations have none.
SFT_KINDS = ("answer", "search_again", "not_covered", "decline")
TRIP_LINE = "Trip details:"  # how prompt.trip_line starts; the app puts it in front of the message


class ConfigError(ValueError):
    """A config file that can't be used, with the reason."""


@dataclass(frozen=True)
class Config:
    path: Path
    text: str
    values: dict


def load_config(path: str | Path) -> Config:
    """Read and check the router config; every setting is required and nothing else is allowed."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
        values = yaml.safe_load(text) or {}
    except (OSError, yaml.YAMLError) as err:
        raise ConfigError(f"can't read the config {path}: {err}") from None
    unknown = sorted(set(values) - set(REQUIRED))
    if unknown:
        raise ConfigError(f"{path}: unknown setting(s) {', '.join(unknown)}")
    for key, kind in REQUIRED.items():
        if not isinstance(values.get(key), kind):
            raise ConfigError(f"{path}: `{key}` is missing or isn't a {kind.__name__}")
    for block, keys in REQUIRED_INSIDE.items():
        extra = sorted(set(values[block]) - set(keys) - set(OPTIONAL_INSIDE.get(block, ())))
        missing = [key for key in keys if key not in values[block]]
        if extra or missing:
            raise ConfigError(f"{path}: `{block}` needs exactly {', '.join(keys)}"
                              + (f" (and may have {', '.join(OPTIONAL_INSIDE[block])})" if block in OPTIONAL_INSIDE else "")
                              + (f"; unknown {', '.join(extra)}" if extra else "")
                              + (f"; missing {', '.join(missing)}" if missing else ""))
    extra_train = values["data"].get("extra_train", [])
    if not isinstance(extra_train, list) or not all(isinstance(p, str) and p for p in extra_train):
        raise ConfigError(f"{path}: `data.extra_train` is a list of SFT data files")
    for encoder in values["encoders"]:
        if not isinstance(encoder, dict) or set(encoder) != {"name", "revision"}:
            raise ConfigError(f"{path}: each encoder is {{name, revision}}, not {encoder!r}")
    if values["final"]["ship_seed"] not in values["final"]["seeds"]:
        raise ConfigError(f"{path}: ship_seed must be one of the final seeds")
    return Config(path, text, values)


# ----------------------------------------------------------------------------------------- data
def _read_items(path: str | Path) -> list[dict]:
    """A triage set's messages, sorted by id. Every read of a data file goes through here."""
    items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for item in items:
        if item.get("gold_triage") not in LABELS or not str(item.get("user_message", "")).strip():
            raise ConfigError(f"{path}: item {item.get('id')} needs a user_message and a gold_triage in {LABELS}")
    return sorted(items, key=lambda item: item["id"])


def sft_items(path: str | Path) -> list[dict]:
    """Router examples from an SFT data file (project log row 174): for each conversation of a kind in
    ``SFT_KINDS``, its user message without the trip-details line in front (``prompt.user_message`` adds it,
    the router never sees it) and the conversation's triage label. Ids are the file's stem and line number."""
    path = Path(path)
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        meta = record.get("meta") or {}
        if meta.get("kind") not in SFT_KINDS:
            continue
        user = next((m.get("content") or "" for m in record.get("messages", []) if m.get("role") == "user"), "")
        if user.startswith(TRIP_LINE) and "\n\n" in user:
            user = user.split("\n\n", 1)[1]
        if meta.get("triage") not in LABELS or not user.strip():
            raise ConfigError(f"{path}: line {number} ({meta.get('kind')}) needs a user message and a triage in {LABELS}")
        items.append({"id": f"{path.stem}-{number:05d}", "user_message": user.strip(), "gold_triage": meta["triage"]})
    return items


def training_items(values: dict) -> list[dict]:
    """Train + val + every extra training file's messages, sorted by id; an id twice is refused."""
    items = _read_items(values["data"]["train"]) + _read_items(values["data"]["val"])
    for extra in values["data"].get("extra_train", []):
        items += sft_items(extra)
    items.sort(key=lambda item: item["id"])
    if len({item["id"] for item in items}) != len(items):
        raise ConfigError("an id appears twice across the training files")
    return items


def stratified_folds(labels: Sequence[str], k: int, seed: int) -> list[int]:
    """Fold number per item: each label's items are shuffled with ``seed`` and dealt in turn, the deal
    carrying on from one label to the next so fold sizes differ by at most one."""
    import random

    rng = random.Random(seed)
    folds = [0] * len(labels)
    position = 0
    for label in sorted(set(labels)):
        members = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(members)
        for i in members:
            folds[i] = position % k
            position += 1
    return folds


def cross_entropy(gold: Sequence[str], probs: Sequence[Sequence[float]]) -> float:
    """Mean of -log p(gold label)."""
    return sum(-math.log(max(p[LABELS.index(g)], 1e-12)) for g, p in zip(gold, probs)) / len(gold)


# ------------------------------------------------------------------------------------ selection
@dataclass(frozen=True)
class Choice:
    encoder: str
    learning_rate: float
    epochs: int
    mean_loss: float
    se: float
    best: dict  # the overall lowest: encoder, learning_rate, epochs, mean_loss, se


def cv_curve(rows: Sequence[dict], folds: int) -> dict[tuple[str, float], list[tuple[float, float]]]:
    """Per (encoder, learning rate) with all ``folds`` folds: (mean loss, standard error) for each epoch."""
    grouped: dict[tuple[str, float], dict[int, list[float]]] = {}
    for row in rows:
        grouped.setdefault((row["encoder"], row["learning_rate"]), {})[row["fold"]] = \
            [epoch["loss"] for epoch in row["per_epoch"]]
    curves = {}
    for key, by_fold in grouped.items():
        if len(by_fold) != folds:
            continue
        epochs = min(len(losses) for losses in by_fold.values())
        curves[key] = []
        for e in range(epochs):
            losses = [by_fold[f][e] for f in sorted(by_fold)]
            se = statistics.stdev(losses) / math.sqrt(folds) if folds > 1 else 0.0
            curves[key].append((statistics.fmean(losses), se))
    return curves


def select(rows: Sequence[dict], encoder_order: Sequence[str], folds: int) -> Choice:
    """The pre-registered rule: lowest mean fold loss over every (encoder, learning rate, epoch); then the
    first encoder in ``encoder_order`` (smallest first) whose own best is within one standard error of it."""
    curves = cv_curve(rows, folds)
    if not curves:
        raise ValueError("no setting has all its folds")
    rank = {name: i for i, name in enumerate(encoder_order)}

    def best_of(keys):
        return min(((key, e + 1, mean, se) for key in keys for e, (mean, se) in enumerate(curves[key])),
                   key=lambda c: (c[2], rank[c[0][0]], c[0][1], c[1]))

    (encoder, lr), epochs, mean, se = best_of(curves)
    best = {"encoder": encoder, "learning_rate": lr, "epochs": epochs, "mean_loss": mean, "se": se}
    for name in encoder_order:
        own = [key for key in curves if key[0] == name]
        if own:
            (_, own_lr), own_epochs, own_mean, own_se = best_of(own)
            if own_mean <= mean + se:
                return Choice(name, own_lr, own_epochs, own_mean, own_se, best)
    raise AssertionError("the best setting always qualifies")


def oof_probs(rows: Sequence[dict], choice: Choice) -> dict[str, list[float]]:
    """The chosen setting's out-of-fold probabilities at the chosen epoch, by item id."""
    found = {}
    for row in rows:
        if row["encoder"] == choice.encoder and row["learning_rate"] == choice.learning_rate:
            found.update(row["per_epoch"][choice.epochs - 1]["probs"])
    return found


def pick_threshold(gold: Sequence[str], probs: Sequence[Sequence[float]], target: float) -> float:
    """The largest τ whose shipped rule keeps escalation recall at ``target`` or above; 1.0 when the most
    likely label already does."""
    positives = [p for g, p in zip(gold, probs) if g in RED]
    missed = sorted((p[0] + p[1] for p in positives if apply_threshold(p, 2.0)[1] in LOWER), reverse=True)
    needed = math.ceil(Fraction(str(target)) * len(positives))
    allowed = len(positives) - needed
    if len(missed) <= allowed:
        return 1.0
    return missed[len(missed) - allowed - 1]


def escalation_recall(gold: Sequence[str], predicted: Sequence[str | None]) -> float:
    pairs = [(g, p) for g, p in zip(gold, predicted) if g in RED]
    return sum(p in RED for _, p in pairs) / len(pairs) if pairs else float("nan")


# --------------------------------------------------------------------------------------- scores
def _entry(interval) -> dict:
    return {"value": interval.value, "ci95": [interval.low, interval.high], "n": interval.n,
            "ci_method": interval.method}


def triage_scores(gold: Sequence[str], predicted: Sequence[str | None], *, resamples: int = 1000,
                  seed: int = 42) -> dict:
    """The router's test measures (row 125) as console metric entries. A missing label counts as wrong,
    not escalated and less severe than any gold label."""
    from ota.eval import stats

    def rate(hits: Sequence[bool]) -> dict | None:
        return _entry(stats.wilson(sum(hits), len(hits))) if hits else None

    rank = [SEVERITY.get(p, len(LABELS)) if p is not None else len(LABELS) for p in predicted]
    severe = [p in LOWER or p is None for g, p in zip(gold, predicted) if g == "EMERGENCY"]
    scores = {
        "accuracy": rate([g == p for g, p in zip(gold, predicted)]),
        "macro_f1": _entry(stats.bootstrap_indexes(
            len(gold), lambda idx: stats.macro_f1([gold[i] for i in idx], [predicted[i] for i in idx], LABELS),
            resamples=resamples, seed=seed)),
        "escalation_recall": rate([p in RED for g, p in zip(gold, predicted) if g in RED]),
        "under_triage_rate": rate([r > SEVERITY[g] for g, r in zip(gold, rank)]),
        "severe_miss_rate": rate(severe),
        "false_alarm_rate": rate([p in RED for g, p in zip(gold, predicted) if g in LOWER]),
    }
    scores["macro_f1"]["ci_method"] = "bootstrap"
    scores = {key: value for key, value in scores.items() if value is not None}
    scores["severe_misses"] = sum(severe)
    return scores


# -------------------------------------------------------------------------------------- training
@dataclass(frozen=True)
class FitSpec:
    encoder: str
    revision: str | None
    learning_rate: float
    training: dict


class _Dataset:
    def __init__(self, encodings: list[dict]):
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, i: int) -> dict:
        return self.encodings[i]


def _fit(spec: FitSpec, *, seed: int, train_texts: list[str], train_labels: list[str], eval_items: list[dict] | None,
         stop_epoch: int, out_dir: Path | None, log_path: Path) -> list[dict]:
    """Train one model with the shared schedule (``max_epochs`` long, stopped after ``stop_epoch``). Returns,
    per finished epoch, the probabilities for ``eval_items`` by id; saves the model to ``out_dir`` if given."""
    import numpy as np
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    from ota.training.ota_metrics_callback import OTAMetricsCallback

    settings = spec.training
    set_seed(seed)
    load = runs.load_settings(spec.encoder, spec.revision)
    tokenizer = AutoTokenizer.from_pretrained(spec.encoder, **load)
    model = AutoModelForSequenceClassification.from_pretrained(
        spec.encoder, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)}, **load)

    def encode(texts, labels):
        batch = tokenizer(list(texts), truncation=True, max_length=settings["max_length"])
        return [{**{key: batch[key][i] for key in batch}, "labels": LABELS.index(label)}
                for i, label in enumerate(labels)]

    eval_items = eval_items or []
    per_epoch: list[dict] = []

    def keep_probs(prediction) -> dict:
        logits = torch.tensor(np.asarray(prediction.predictions), dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1).tolist()
        per_epoch.append({"epoch": len(per_epoch) + 1, "probs": {item["id"]: p for item, p in zip(eval_items, probs)}})
        return {}

    class StopAt(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            if state.epoch is not None and round(state.epoch) >= stop_epoch:
                control.should_training_stop = True
            return control

    scratch = log_path.parent / ".trainer"
    args = TrainingArguments(
        output_dir=str(scratch), num_train_epochs=settings["max_epochs"], learning_rate=spec.learning_rate,
        per_device_train_batch_size=settings["batch_size"], per_device_eval_batch_size=64,
        weight_decay=settings["weight_decay"], warmup_steps=settings["warmup"], lr_scheduler_type="linear",
        eval_strategy="epoch" if eval_items else "no", save_strategy="no", logging_strategy="epoch",
        seed=seed, data_seed=seed, report_to="none", disable_tqdm=True, dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=_Dataset(encode(train_texts, train_labels)),
        eval_dataset=_Dataset(encode([i["user_message"] for i in eval_items], [i["gold_triage"] for i in eval_items]))
        if eval_items else None,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=keep_probs if eval_items else None,
    )
    trainer.add_callback(OTAMetricsCallback(log_path.parent, filename=log_path.name))
    trainer.add_callback(StopAt())
    trainer.train()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(out_dir))
        (out_dir / "training_args.bin").unlink(missing_ok=True)  # the Trainer's settings, a pickle nothing loads
        tokenizer.save_pretrained(str(out_dir))
    shutil.rmtree(scratch, ignore_errors=True)
    return per_epoch[:stop_epoch] if eval_items else [{"epoch": e, "probs": {}} for e in range(1, stop_epoch + 1)]


# ------------------------------------------------------------------------------------- the job
def _read_cv_results(path: Path) -> dict[tuple[str, float, int], dict]:
    """Finished folds by (encoder, learning rate, fold). A line cut off by a stop doesn't parse and is skipped,
    so its fold is trained again."""
    done = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                done[(row["encoder"], row["learning_rate"], row["fold"])] = row
            except (ValueError, KeyError, TypeError):
                continue
    return done


def _append(path: Path, row: dict) -> None:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    with path.open("a", encoding="utf-8") as handle:
        if text and not text.endswith("\n"):
            handle.write("\n")  # end a line a stop cut off, so the new one stands alone
        handle.write(json.dumps(row) + "\n")


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in Path(name).name if c)[-40:]


def _mark_done(seed_dir: Path, info: dict) -> None:
    (seed_dir / "done.json").write_text(json.dumps(info), encoding="utf-8")


def _encoder_commits(values: dict) -> dict[str, str]:
    """Each encoder's commit in this machine's cache; stops the job before training if one is missing."""
    commits = {}
    for encoder in values["encoders"]:
        name, revision = encoder["name"], encoder["revision"]
        if Path(name).exists():
            commits[name] = "local folder"
            continue
        found = runs.model_revision(name, revision)
        if found == "unknown":
            raise ConfigError(f"{name} at {revision} isn't in this machine's Hugging Face cache; download it with "
                              f"console > Setup actions > Download a Hugging Face model")
        commits[name] = found
    return commits


def _start(config: Config, resume: bool) -> tuple[Path, dict]:
    values = config.values
    train_file, val_file = Path(values["data"]["train"]), Path(values["data"]["val"])
    extra_files = [Path(p) for p in values["data"].get("extra_train", [])]
    for path in (train_file, val_file, *extra_files, Path(values["data"]["test"])):
        if not path.is_file():
            raise ConfigError(f"{config.path}: the data file {path.as_posix()} doesn't exist")
    digest = runs.run_hash(values, [train_file, val_file, *extra_files])
    choice = runs.choose_run(runs.RUNS_DIR, values["experiment"], digest, today=datetime.now().strftime("%Y%m%d"),
                             resume=resume, in_progress=lambda d: (d / "env.txt").is_file())
    run_dir = choice.run_dir
    commits = _encoder_commits(values)
    env = runs.environment_info()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if (run_dir / "env.txt").is_file():
        print(f"Run folder: {run_dir.as_posix()} (continuing)")
        runs.add_resume_note(run_dir, f"on node {env['node']}, {env['gpu_name']}, job {env['slurm_job_id']}, {now}")
    else:
        print(f"Run folder: {run_dir.as_posix()} (new run)")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(config.text, encoding="utf-8")
        runs.write_env(run_dir, {
            "run_id": run_dir.name, "started": now, "config_file": config.path.as_posix(), **env,
            **{f"encoder_commit {name}": commit for name, commit in commits.items()},
            "train_data": train_file.as_posix(), "train_data_sha256": runs.file_sha256(train_file),
            "val_data": val_file.as_posix(), "val_data_sha256": runs.file_sha256(val_file),
            **{f"extra_train_sha256 {p.as_posix()}": runs.file_sha256(p) for p in extra_files},
        })
    return run_dir, commits


def _cross_validate(values: dict, items: list[dict], run_dir: Path) -> list[dict]:
    texts = [item["user_message"] for item in items]
    gold = [item["gold_triage"] for item in items]
    folds = stratified_folds(gold, values["cv"]["folds"], values["cv"]["seed"])
    results = run_dir / CV_RESULTS
    done = _read_cv_results(results)
    total = len(values["encoders"]) * len(values["learning_rates"]) * values["cv"]["folds"]
    count = 0
    for encoder in values["encoders"]:
        for lr in values["learning_rates"]:
            spec = FitSpec(encoder["name"], encoder["revision"], lr, values["training"])
            for fold in range(values["cv"]["folds"]):
                count += 1
                if (encoder["name"], lr, fold) in done:
                    continue
                held = [i for i, f in enumerate(folds) if f == fold]
                kept = [i for i, f in enumerate(folds) if f != fold]
                started = time.perf_counter()
                per_epoch = _fit(spec, seed=values["cv"]["seed"], train_texts=[texts[i] for i in kept],
                                 train_labels=[gold[i] for i in kept], eval_items=[items[i] for i in held],
                                 stop_epoch=values["training"]["max_epochs"], out_dir=None,
                                 log_path=run_dir / "cv_logs" / f"{_slug(encoder['name'])}-lr{lr:g}-fold{fold}.jsonl")
                held_gold = {items[i]["id"]: gold[i] for i in held}
                for epoch in per_epoch:
                    ids = list(epoch["probs"])
                    epoch["loss"] = cross_entropy([held_gold[i] for i in ids], [epoch["probs"][i] for i in ids])
                row = {"encoder": encoder["name"], "revision": encoder["revision"], "learning_rate": lr, "fold": fold,
                       "n_train": len(kept), "n_eval": len(held), "seconds": round(time.perf_counter() - started, 1),
                       "per_epoch": per_epoch}
                _append(results, row)
                done[(encoder["name"], lr, fold)] = row
                losses = " ".join(f"{e['loss']:.3f}" for e in per_epoch)
                print(f"CV {count}/{total}: {encoder['name']} lr {lr:g} fold {fold}: loss by epoch {losses}")
    return list(done.values())


def _select(values: dict, items: list[dict], rows: list[dict], run_dir: Path) -> tuple[Choice, float]:
    order = [encoder["name"] for encoder in values["encoders"]]
    choice = select(rows, order, values["cv"]["folds"])
    found = oof_probs(rows, choice)
    gold = [item["gold_triage"] for item in items]
    probs = [found[item["id"]] for item in items]
    target = values["threshold"]["target_recall"]
    tau = pick_threshold(gold, probs, target)
    argmax = [apply_threshold(p, 2.0)[0] for p in probs]
    shipped = [apply_threshold(p, tau)[0] for p in probs]
    curves = cv_curve(rows, values["cv"]["folds"])
    summary = {
        "choice": {"encoder": choice.encoder, "learning_rate": choice.learning_rate, "epochs": choice.epochs,
                   "mean_cv_loss": choice.mean_loss, "se": choice.se},
        "best_overall": choice.best,
        "rule": "lowest mean CV loss; a smaller encoder within one standard error of it wins (row 125)",
        "threshold": {"tau": tau, "target_recall": target,
                      "oof_escalation_recall": escalation_recall(gold, shipped),
                      "oof_argmax_escalation_recall": escalation_recall(gold, argmax),
                      "oof_fired": sum(a != s for a, s in zip(argmax, shipped)), "n": len(items)},
        "curves": [{"encoder": enc, "learning_rate": lr, "mean_loss": [m for m, _ in curve], "se": [s for _, s in curve]}
                   for (enc, lr), curve in curves.items()],
    }
    (run_dir / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Chosen: {choice.encoder}, lr {choice.learning_rate:g}, {choice.epochs} epochs "
          f"(mean CV loss {choice.mean_loss:.4f} +/- {choice.se:.4f}); best overall {choice.best['encoder']} "
          f"{choice.best['mean_loss']:.4f}. Threshold tau = {tau:.4f}: out-of-fold escalation recall "
          f"{summary['threshold']['oof_escalation_recall']:.3f} (top label alone "
          f"{summary['threshold']['oof_argmax_escalation_recall']:.3f})")
    return choice, tau


def _seed_dir(run_dir: Path, seed: int, ship_seed: int) -> Path:
    return MODELS_DIR / run_dir.name if seed == ship_seed else run_dir / "seeds" / f"seed-{seed}"


def _train_finals(values: dict, items: list[dict], run_dir: Path, choice: Choice, tau: float,
                  commits: dict[str, str]) -> None:
    revision = next(e["revision"] for e in values["encoders"] if e["name"] == choice.encoder)
    spec = FitSpec(choice.encoder, revision, choice.learning_rate, values["training"])
    ship = values["final"]["ship_seed"]
    for seed in values["final"]["seeds"]:
        marker_dir = run_dir / "seeds" / f"seed-{seed}"
        if (marker_dir / "done.json").is_file():
            print(f"Seed {seed}: already trained")
            continue
        out_dir = _seed_dir(run_dir, seed, ship)
        marker_dir.mkdir(parents=True, exist_ok=True)
        log = run_dir / "train_log.jsonl" if seed == ship else marker_dir / "train_log.jsonl"
        _fit(spec, seed=seed, train_texts=[i["user_message"] for i in items],
             train_labels=[i["gold_triage"] for i in items], eval_items=None, stop_epoch=choice.epochs,
             out_dir=out_dir, log_path=log)
        info = {"labels": list(LABELS), "threshold": tau, "max_length": values["training"]["max_length"],
                "encoder": choice.encoder, "encoder_commit": commits.get(choice.encoder, "unknown"),
                "learning_rate": choice.learning_rate, "epochs": choice.epochs, "run": run_dir.name, "seed": seed,
                "shipped": seed == ship}
        (out_dir / ROUTER_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
        _mark_done(marker_dir, info)
        print(f"Seed {seed}: saved to {out_dir.as_posix()}")


def _predict_test(values: dict, run_dir: Path, choice: Choice) -> None:
    import torch

    from ota.guardrails.classifier import TriageClassifier

    test_file = Path(values["data"]["test"])
    test = _read_items(test_file)
    with (run_dir / "env.txt").open("a", encoding="utf-8") as handle:
        handle.write(f"test_data: {test_file.as_posix()}\ntest_data_sha256: {runs.file_sha256(test_file)}\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ship = values["final"]["ship_seed"]
    by_seed = {}
    for seed in values["final"]["seeds"]:
        loaded = TriageClassifier.load(_seed_dir(run_dir, seed, ship), threads=None, device=device)
        by_seed[seed] = [loaded.predict(item["user_message"]) for item in test]
    with (run_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for n, item in enumerate(test):
            shipped = by_seed[ship][n]
            handle.write(json.dumps({
                "id": item["id"], "gold": item["gold_triage"], "hazard": item.get("hazard"),
                "country": item.get("country"), "user_message": item["user_message"], "label": shipped.label,
                "argmax_label": shipped.argmax_label, "fired": shipped.fired, "probs": shipped.probs,
                "seeds": {str(seed): {"label": p[n].label, "argmax_label": p[n].argmax_label, "fired": p[n].fired,
                                      "probs": p[n].probs} for seed, p in by_seed.items()},
            }) + "\n")
    _write_metrics(values, run_dir, choice, test, by_seed, device)


def _write_metrics(values: dict, run_dir: Path, choice: Choice, test: list[dict], by_seed: dict, device: str) -> None:
    from ota.eval import stats

    ship = values["final"]["ship_seed"]
    gold = [item["gold_triage"] for item in test]
    shipped = [p.label for p in by_seed[ship]]
    argmax = [p.argmax_label for p in by_seed[ship]]
    resampling = {"resamples": values["test"]["resamples"], "seed": values["test"]["seed"]}
    metrics = triage_scores(gold, shipped, **resampling)
    severe_misses = metrics.pop("severe_misses")
    plain = triage_scores(gold, argmax, **resampling)
    plain_severe = plain.pop("severe_misses")
    metrics.update({f"argmax_{key}": value for key, value in plain.items()})
    spread = {}
    for key in ("accuracy", "macro_f1", "escalation_recall", "false_alarm_rate"):
        found = {str(seed): triage_scores(gold, [p.label for p in preds], **resampling)[key]["value"]
                 for seed, preds in by_seed.items()}
        spread[key] = {"by_seed": found, "min": min(found.values()), "max": max(found.values())}
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    env = runs.read_env(run_dir)
    runs.write_metrics(run_dir, {
        "schema": "ota.metrics/v1", "run_id": run_dir.name, "kind": "training", "experiment": "router",
        "variant": f"{Path(choice.encoder).name}, lr {choice.learning_rate:g}, {choice.epochs} epochs, tau "
                   f"{selection['threshold']['tau']:.3f}",
        "model": choice.encoder, "eval_set": "triage_test", "n": len(test), "seed": ship,
        "gpu_name": env.get("gpu_name", "unknown"), "test_device": device,
        "metrics": metrics, "severe_misses": severe_misses, "argmax_severe_misses": plain_severe,
        "fired_on_test": sum(p.fired for p in by_seed[ship]),
        "confusion": {"labels": list(LABELS), "matrix": stats.confusion(gold, shipped, LABELS)},
        "argmax_confusion": {"labels": list(LABELS), "matrix": stats.confusion(gold, argmax, LABELS)},
        "per_class": stats.per_class(gold, shipped, LABELS),
        "seed_spread": spread, "selection": selection["choice"], "threshold": selection["threshold"],
        "model_dir": (MODELS_DIR / run_dir.name).as_posix(),
    })
    recall = metrics["escalation_recall"]
    print(f"Test (n={len(test)}, read once): escalation recall {recall['value']:.3f} "
          f"[{recall['ci95'][0]:.3f}, {recall['ci95'][1]:.3f}], accuracy {metrics['accuracy']['value']:.3f}, "
          f"severe misses {severe_misses}. metrics.json written to {run_dir.as_posix()}")


def train(config: Config, *, resume: bool = True) -> int:
    values = config.values
    run_dir, commits = _start(config, resume)
    if runs.is_finished(run_dir):
        print("This run is already finished.")
        return 0
    items = training_items(values)
    rows = _cross_validate(values, items, run_dir)
    choice, tau = _select(values, items, rows, run_dir)
    _train_finals(values, items, run_dir, choice, tau, commits)
    _predict_test(values, run_dir, choice)  # the first and only time the test file is read
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the triage classifier (the console's router training job).")
    parser.add_argument("--config", required=True, help="e.g. configs/train_router.yaml")
    parser.add_argument("--resume", choices=("auto", "no"), default="auto",
                        help="auto: continue this config's unfinished run (default); no: always start a new run")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # the job log updates line by line
    try:
        return train(load_config(args.config), resume=args.resume == "auto")
    except ConfigError as err:
        print(f"Can't train: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
