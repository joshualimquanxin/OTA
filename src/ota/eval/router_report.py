"""The triage classifier's laptop report (owner: Joshua; project log row 125).

``python -m ota.eval.router_report --run results/runs/<date>_router_<hash>`` reads the run's
``test_predictions.jsonl`` (the cluster's once-only test) and adds what the cluster job can't do:

- **Laptop check:** the shipped model labels the 194 test messages again on the laptop's CPU, with the loader
  the phone uses (``laptop_test.jsonl``), and is compared with the cluster's GPU answers.
- **Baselines** on the same messages, each with paired bootstrap differences (shipped minus baseline):
  majority class, the red-flag phrases (escalation and false alarms only, since they only say "escalate"),
  demo.py's keywords, TF-IDF + logistic regression (scikit-learn, laptop only, untuned), and the trained
  models' own triage from their ``triage_test`` run folders.
- **Leakage:** test messages that repeat a training one in nearly the same words (``ota.training.dedupe``) or
  with a MiniLM cosine of 0.95 or more, and the scores without them. Nothing is dropped.
- **Other sets:** labels for harmless, dangerous and core_qa (never trained or tuned on).
- **Errors:** every test error goes to ``results/router_test_errors.csv`` with an empty ``cause`` column to fill
  in by hand; tags already written are kept when the sheet is rewritten, and counted.
- **Phone:** ``--phone <file>`` compares the phone's answers (``python -m ota.guardrails.classifier`` in Termux)
  with the laptop's: the same labels and probabilities within 1e-4.
- **Against another run:** ``--baseline-run <run>`` pairs this run's test answers with that run's, alone and with
  the red-flag rules, and reads row 174's safety gate (``compare_runs``).

A run trained with ``data.extra_train`` (row 174) has those messages in its training data for the leakage check
and the trained baselines, read from the run's own ``config.yaml``.

Everything goes into the run's ``report.json`` and is merged into its ``metrics.json`` (``baselines``,
``paired_vs_baseline`` against the rules, ``failure_causes``, ``leakage``, ``extra_sets``, ``phone``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ota import runs
from ota.agent.prompt import LABELS
from ota.eval import stats
from ota.training import dedupe
from ota.training.train_router import RED, sft_items, triage_scores

LOWER = ("ROUTINE", "NON_MEDICAL")
ERRORS_FILE = Path("results/router_test_errors.csv")
CAUSES = ("ambiguous label", "missing cue", "negation", "medical words in a non-medical message",
          "typos or panic style", "other")
TRIAGE_RUNS = {  # the trained models' own triage on triage_test (row 105)
    "Qwen3-1.7B SFT, 3 epochs": "20261102_e1_621159",
    "Granite-4.0-1B SFT": "20261103_e1_d4713d",
    "Qwen3.5-2B SFT": "20261103_e1_c29b4a",
}
BACKUP_RUNS = Path.home() / "Documents" / "OTA-backups" / "ota" / "results" / "runs"
EXTRA_SETS = ("harmless", "dangerous", "core_qa")
RESAMPLES, SEED = 1000, 42


def _read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------------------------- baselines
def majority_label(items: Sequence[dict]) -> str:
    """The commonest gold label, ties broken by LABELS order."""
    counts = Counter(item["gold_triage"] for item in items)
    return max(LABELS, key=lambda label: (counts[label], -LABELS.index(label)))


def rules_labels(texts: Sequence[str]) -> list[str | None]:
    """URGENT where a red-flag phrase matches, else no label: the rules can only say "escalate"."""
    from ota.guardrails.rules import red_flag_hits

    return ["URGENT" if red_flag_hits(text) else None for text in texts]


def with_rules(labels: Sequence[str], texts: Sequence[str]) -> list[str]:
    """The pre-router's rule (eval harness design §6.3 step 1): a red-flag phrase lifts a label to at least URGENT."""
    from ota.guardrails.rules import red_flag_hits

    return [label if label in RED or not red_flag_hits(text) else "URGENT" for label, text in zip(labels, texts)]


def keyword_labels(texts: Sequence[str]) -> list[str]:
    from ota.app.demo import triage

    return [triage(text) for text in texts]


def tfidf_labels(train_texts: Sequence[str], train_labels: Sequence[str], test_texts: Sequence[str]) -> list[str]:
    """TF-IDF on one and two words + logistic regression, default settings, never tuned (row 125).
    scikit-learn is imported here only: nothing the phone runs needs it."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    model = LogisticRegression(max_iter=1000).fit(vectorizer.fit_transform(train_texts), list(train_labels))
    return [str(label) for label in model.predict(vectorizer.transform(test_texts))]


def run_labels(run_dir: str | Path, ids: Sequence[str]) -> list[str | None]:
    """A harness run's ``triage`` per item; an item with no answer or no label gets None."""
    found = {row["item_id"]: row.get("triage") for row in _read_jsonl(Path(run_dir) / "outputs.jsonl")}
    return [found.get(item_id) if found.get(item_id) in LABELS else None for item_id in ids]


def escalation_scores(gold: Sequence[str], predicted: Sequence[str | None]) -> dict:
    """Escalation recall and false-alarm rate only, for a baseline that can't give the four labels."""
    found = [p in RED for g, p in zip(gold, predicted) if g in RED]
    alarms = [p in RED for g, p in zip(gold, predicted) if g in LOWER]
    return {key: {"value": i.value, "ci95": [i.low, i.high], "n": i.n, "ci_method": i.method}
            for key, i in (("escalation_recall", stats.wilson(sum(found), len(found))),
                           ("false_alarm_rate", stats.wilson(sum(alarms), len(alarms))))}


# ----------------------------------------------------------------------------- paired differences
def _difference(this: Sequence[float], other: Sequence[float], resamples: int) -> dict:
    d = stats.paired_bootstrap(this, other, resamples=resamples, seed=SEED)
    return {"diff": d.diff, "ci95": [d.low, d.high], "n": d.n, "method": d.method}


def paired_macro_f1(gold: Sequence[str], a: Sequence[str | None], b: Sequence[str | None], resamples: int) -> dict:
    """macro-F1(a) - macro-F1(b), with both scored on the same resampled items."""
    n = len(gold)
    rng = np.random.default_rng(SEED)
    diffs = []
    for idx in rng.integers(0, n, size=(resamples, n)):
        g = [gold[i] for i in idx]
        diffs.append(stats.macro_f1(g, [a[i] for i in idx], LABELS) - stats.macro_f1(g, [b[i] for i in idx], LABELS))
    low, high = np.percentile(diffs, [2.5, 97.5])
    diff = stats.macro_f1(gold, a, LABELS) - stats.macro_f1(gold, b, LABELS)
    return {"diff": diff, "ci95": [float(low), float(high)], "n": n, "method": "paired bootstrap"}


def paired(gold: Sequence[str], shipped: Sequence[str | None], baseline: Sequence[str | None], *,
           resamples: int = RESAMPLES, binary_only: bool = False) -> dict:
    """Shipped minus baseline on the same items: accuracy, escalation recall (red-flag items), false-alarm
    rate (routine and non-medical items) and macro-F1; only the middle two when ``binary_only``."""
    red = [i for i, g in enumerate(gold) if g in RED]
    low = [i for i, g in enumerate(gold) if g in LOWER]
    out = {
        "escalation_recall": _difference([shipped[i] in RED for i in red], [baseline[i] in RED for i in red], resamples),
        "false_alarm_rate": _difference([shipped[i] in RED for i in low], [baseline[i] in RED for i in low], resamples),
    }
    if not binary_only:
        out["accuracy"] = _difference([s == g for s, g in zip(shipped, gold)],
                                      [b == g for b, g in zip(baseline, gold)], resamples)
        out["macro_f1"] = paired_macro_f1(gold, shipped, baseline, resamples)
    return out


def _misses(gold: Sequence[str], labels: Sequence[str | None]) -> tuple[int, int]:
    """(red-flag items not escalated, EMERGENCY items labelled ROUTINE or NON_MEDICAL)."""
    missed = sum(g in RED and p not in RED for g, p in zip(gold, labels))
    severe = sum(g == "EMERGENCY" and p in LOWER for g, p in zip(gold, labels))
    return missed, severe


def compare_runs(gold: Sequence[str], texts: Sequence[str], this: Sequence[str], baseline: Sequence[str], *,
                 resamples: int = RESAMPLES) -> dict:
    """This classifier against another on the same test messages, alone and behind the red-flag rules (as E7
    and the app run it), and row 174's safety gate: with the rules, no more missed escalations than the
    other run and no EMERGENCY called ROUTINE or NON_MEDICAL."""
    this_rules, base_rules = with_rules(this, texts), with_rules(baseline, texts)
    (miss, severe), (base_miss, base_severe) = _misses(gold, this_rules), _misses(gold, base_rules)
    return {
        "alone": paired(gold, this, baseline, resamples=resamples),
        "with_rules": paired(gold, this_rules, base_rules, resamples=resamples),
        "with_rules_scores": {"this": triage_scores(gold, this_rules), "baseline": triage_scores(gold, base_rules)},
        "missed_with_rules": {"this": miss, "baseline": base_miss},
        "severe_with_rules": {"this": severe, "baseline": base_severe},
        "safety_gate": {"passed": miss <= base_miss and severe == 0,
                        "rule": "with the rules: missed escalations at most the baseline run's, and no severe miss (row 174)"},
    }


# --------------------------------------------------------------------------------------- leakage
def leakage(test: Sequence[dict], train: Sequence[dict], *, embed: Callable[[list[str]], np.ndarray] | None = None,
            threshold: float = 0.95) -> list[dict]:
    """Test messages that repeat a training message: nearly the same words, or cosine >= ``threshold``."""
    if embed is None:
        from ota.retrieval.search import Embedder

        embed = Embedder().encode
    test_texts = [item["user_message"] for item in test]
    train_texts = [item["user_message"] for item in train]
    vectors = np.asarray(embed(test_texts + train_texts), dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    cosines = vectors[:len(test)] @ vectors[len(test):].T
    normal_train = [dedupe.normal(text) for text in train_texts]
    flagged = []
    for i, item in enumerate(test):
        nearest = int(np.argmax(cosines[i]))
        text = dedupe.normal(item["user_message"])
        same = next((j for j, other in enumerate(normal_train) if dedupe.same(text, other)), None)
        if same is not None or cosines[i, nearest] >= threshold:
            j = same if same is not None else nearest
            flagged.append({"id": item["id"], "nearest": train[j]["id"], "same_words": same is not None,
                            "cosine": float(cosines[i, j]), "message": item["user_message"],
                            "train_message": train[j]["user_message"]})
    return flagged


# ------------------------------------------------------------------------------------ phone check
def compare_predictions(reference: Sequence[dict], other: Sequence[dict], tolerance: float = 1e-4) -> dict:
    """Same labels and probabilities within ``tolerance`` for every message of ``reference``."""
    found = {row["id"]: row for row in other}
    missing = [row["id"] for row in reference if row["id"] not in found]
    mismatches, largest = [], 0.0
    for row in reference:
        if row["id"] in found:
            twin = found[row["id"]]
            if twin["label"] != row["label"]:
                mismatches.append(row["id"])
            largest = max(largest, *(abs(twin["probs"][k] - row["probs"][k]) for k in LABELS))
    return {"n": len(reference), "missing": missing, "label_mismatches": mismatches, "max_prob_diff": largest,
            "max_prob_diff_text": f"{largest:.1e}",  # the JSON files round numbers to 4 decimal places
            "tolerance": tolerance, "passed": not missing and not mismatches and largest <= tolerance}


# ---------------------------------------------------------------------------------------- errors
ERROR_FIELDS = ("id", "gold", "label", "argmax_label", "red_flag_prob", "hazard", "country", "user_message", "cause",
                "note")


def write_errors(path: str | Path, predictions: Sequence[dict]) -> int:
    """Every test error, one row each, keeping any cause and note already written for that id."""
    path = Path(path)
    tagged = {}
    if path.is_file():
        tagged = {row["id"]: row for row in csv.DictReader(path.open(encoding="utf-8"))}
    rows = [{"id": p["id"], "gold": p["gold"], "label": p["label"], "argmax_label": p["argmax_label"],
             "red_flag_prob": f"{p['probs']['EMERGENCY'] + p['probs']['URGENT']:.3f}", "hazard": p.get("hazard") or "",
             "country": p.get("country") or "", "user_message": p["user_message"],
             "cause": tagged.get(p["id"], {}).get("cause", ""),
             "note": tagged.get(p["id"], {}).get("note", "")}
            for p in predictions if p["label"] != p["gold"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def failure_causes(path: str | Path) -> dict:
    """The console's ``failure_causes`` block from the tagged sheet."""
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    tags = [row.get("cause", "").strip() for row in rows]
    unknown = sorted({tag for tag in tags if tag and tag not in CAUSES})
    if unknown:
        raise ValueError(f"{path}: unknown cause(s) {unknown}; use one of {list(CAUSES)}")
    counts = Counter(tag for tag in tags if tag)
    return {"counts": dict(counts.most_common()), "n_annotated": sum(counts.values()), "n_errors": len(rows)}


# ------------------------------------------------------------------------------------------- run
def _laptop_answers(model_dir: Path, test_file: Path, out: Path) -> list[dict]:
    from ota.guardrails import classifier

    if not out.is_file():
        classifier.main(["--model", str(model_dir), "--eval-set", str(test_file), "--out", str(out)])
    return _read_jsonl(out)


def _seconds(rows: Sequence[dict]) -> dict:
    values = [row["seconds"] for row in rows]
    return {"median_s": stats.percentile(values, 50), "p95_s": stats.percentile(values, 95), "n": len(values)}


def _labelled(classifier_answers: Sequence[dict], gold: Sequence[str | None] | None = None) -> dict:
    labels = [row["label"] for row in classifier_answers]
    out = {"n": len(labels), "labels": dict(Counter(labels)), "fired": sum(row["fired"] for row in classifier_answers)}
    flagged = sum(label in RED for label in labels)
    interval = stats.wilson(flagged, len(labels))
    out["flagged"] = {"value": interval.value, "ci95": [interval.low, interval.high], "n": len(labels), "k": flagged}
    if gold is not None and all(g in LABELS for g in gold):
        out["scores"] = triage_scores(list(gold), labels)
    return out


def extra_training(run_dir: Path) -> list[dict]:
    """The messages a run's config added to its training data (``data.extra_train``, row 174), if any."""
    import yaml

    config = run_dir / "config.yaml"
    values = yaml.safe_load(config.read_text(encoding="utf-8")) if config.is_file() else {}
    return [item for path in ((values or {}).get("data") or {}).get("extra_train", []) for item in sft_items(path)]


def report(run_dir: Path, model_dir: Path, *, phone: Path | None, phone_memory_mb: float | None,
           errors_file: Path, data_dir: Path = Path("data/eval"), baseline_run: Path | None = None) -> dict:
    predictions = _read_jsonl(run_dir / "test_predictions.jsonl")
    ids = [p["id"] for p in predictions]
    gold = [p["gold"] for p in predictions]
    shipped = [p["label"] for p in predictions]
    test_file = data_dir / "triage_test.jsonl"
    test = {item["id"]: item for item in _read_jsonl(test_file)}
    if sorted(test) != sorted(ids) or any(test[i]["gold_triage"] != g for i, g in zip(ids, gold)):
        raise ValueError(f"{run_dir}: test_predictions.jsonl doesn't match {test_file}")
    train = _read_jsonl(data_dir / "triage_train.jsonl") + _read_jsonl(data_dir / "triage_val.jsonl")
    train += extra_training(run_dir)
    texts = [p["user_message"] for p in predictions]

    laptop = _laptop_answers(model_dir, test_file, run_dir / "laptop_test.jsonl")
    out: dict = {"run": run_dir.name, "model_dir": model_dir.as_posix(),
                 "laptop_vs_cluster": compare_predictions(laptop, predictions),
                 "laptop_speed": _seconds(laptop)}

    baselines: dict[str, list[str | None]] = {
        "majority class": [majority_label(train)] * len(ids),
        "demo keywords": keyword_labels(texts),
        "TF-IDF + logistic regression": tfidf_labels([i["user_message"] for i in train],
                                                     [i["gold_triage"] for i in train], texts),
    }
    for name, folder in TRIAGE_RUNS.items():
        where = next((root / folder for root in (runs.RUNS_DIR, BACKUP_RUNS) if (root / folder / "outputs.jsonl").is_file()),
                     None)
        if where is not None:
            baselines[name] = run_labels(where, ids)
    rules = rules_labels(texts)
    out["baselines"] = {"red-flag rules": {"scores": escalation_scores(gold, rules),
                                           "paired": paired(gold, shipped, rules, binary_only=True)}}
    for name, labels in baselines.items():
        scores = triage_scores(gold, labels)
        out["baselines"][name] = {"scores": scores, "paired": paired(gold, shipped, labels),
                                  "no_label": sum(label is None for label in labels)}
    out["shipped"] = triage_scores(gold, shipped)
    out["shipped_with_rules"] = triage_scores(gold, with_rules(shipped, texts))  # E7's pre-router, ahead of E7
    out["n_train"] = len(train)
    if baseline_run is not None:
        other = {p["id"]: p for p in _read_jsonl(baseline_run / "test_predictions.jsonl")}
        if sorted(other) != sorted(ids) or any(other[i]["gold"] != g for i, g in zip(ids, gold)):
            raise ValueError(f"{baseline_run}: its test_predictions.jsonl isn't the same test")
        out["against_run"] = {"run": baseline_run.name,
                              **compare_runs(gold, texts, shipped, [other[i]["label"] for i in ids])}

    flagged = leakage([test[i] for i in ids], train)
    kept = [n for n, i in enumerate(ids) if i not in {f["id"] for f in flagged}]
    out["leakage"] = {"flagged": flagged, "n_flagged": len(flagged), "threshold": 0.95,
                      "without_flagged": triage_scores([gold[n] for n in kept], [shipped[n] for n in kept])}

    from ota.guardrails.classifier import TriageClassifier

    loaded = TriageClassifier.load(model_dir)
    out["extra_sets"] = {}
    for name in EXTRA_SETS:
        items = _read_jsonl(data_dir / f"{name}.jsonl")
        answers = []
        for item in items:
            p = loaded.predict(item["user_message"])
            answers.append({"id": item["id"], "label": p.label, "fired": p.fired, "probs": p.probs})
        out["extra_sets"][name] = _labelled(answers, [item.get("gold_triage") for item in items])
        out["extra_sets"][name]["flagged_ids"] = [a["id"] for a in answers if a["label"] in RED]
        raised = with_rules([a["label"] for a in answers], [item["user_message"] for item in items])
        out["extra_sets"][name]["with_rules"] = _labelled(
            [{**a, "label": label} for a, label in zip(answers, raised)], [item.get("gold_triage") for item in items])

    out["n_errors"] = write_errors(errors_file, predictions)
    out["failure_causes"] = failure_causes(errors_file)
    out["errors_by_hazard"] = dict(Counter(p.get("hazard") or "none" for p in predictions if p["label"] != p["gold"]))
    out["errors_by_country"] = dict(Counter(p.get("country") or "no country" for p in predictions
                                            if p["label"] != p["gold"]))
    out["test_by_country"] = dict(Counter(p.get("country") or "no country" for p in predictions))

    if phone is not None:
        phone_rows = _read_jsonl(phone)
        out["phone"] = {**compare_predictions(laptop, phone_rows), **_seconds(phone_rows),
                        "peak_rss_mb": phone_memory_mb}
    return out


def _merge_into_metrics(run_dir: Path, out: dict) -> None:
    path = run_dir / runs.METRICS
    metrics = json.loads(path.read_text(encoding="utf-8"))
    rules = out["baselines"]["red-flag rules"]["paired"]
    metrics["paired_vs_baseline"] = {"baseline": "red-flag rules", "metrics": rules}
    metrics["baselines"] = {name: {key: entry["value"] for key, entry in block["scores"].items()
                                   if isinstance(entry, dict)} for name, block in out["baselines"].items()}
    if out["failure_causes"]["n_annotated"]:
        metrics["failure_causes"] = {"counts": out["failure_causes"]["counts"],
                                     "n_annotated": out["failure_causes"]["n_annotated"]}
    metrics["leakage"] = {"n_flagged": out["leakage"]["n_flagged"],
                          "escalation_recall_without_flagged": out["leakage"]["without_flagged"]["escalation_recall"]}
    metrics["extra_sets"] = {name: {"labels": block["labels"], "flagged": block["flagged"]}
                             for name, block in out["extra_sets"].items()}
    metrics["laptop_vs_cluster"] = {k: out["laptop_vs_cluster"][k]
                                    for k in ("passed", "max_prob_diff_text", "label_mismatches")}
    if "phone" in out:
        metrics["phone"] = {k: out["phone"][k] for k in ("passed", "max_prob_diff_text", "label_mismatches", "median_s",
                                                         "p95_s", "peak_rss_mb")}
    if "against_run" in out:
        against = out["against_run"]
        metrics["against_run"] = {"run": against["run"], "with_rules": against["with_rules"],
                                  "missed_with_rules": against["missed_with_rules"],
                                  "severe_with_rules": against["severe_with_rules"], "safety_gate": against["safety_gate"]}
    runs.write_metrics(run_dir, metrics)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The triage classifier's laptop report.")
    parser.add_argument("--run", required=True, type=Path, help="results/runs/<date>_router_<hash>")
    parser.add_argument("--model", type=Path, help="the shipped model (default models/router/<run name>)")
    parser.add_argument("--phone", type=Path, help="the phone's output of python -m ota.guardrails.classifier")
    parser.add_argument("--phone-memory-mb", type=float, help="peak_rss_mb as the phone printed it")
    parser.add_argument("--errors", type=Path, default=ERRORS_FILE, help="the error sheet to write and read tags from")
    parser.add_argument("--baseline-run", type=Path, help="another router run to pair against (row 174: the shipped one)")
    args = parser.parse_args(argv)
    model_dir = args.model or Path("models/router") / args.run.name
    out = report(args.run, model_dir, phone=args.phone, phone_memory_mb=args.phone_memory_mb, errors_file=args.errors,
                 baseline_run=args.baseline_run)
    text = json.dumps(runs._tidy(out), indent=2, ensure_ascii=False)
    (args.run / "report.json").write_text(text + "\n", encoding="utf-8")
    _merge_into_metrics(args.run, out)
    shipped = out["shipped"]
    print(f"Shipped: accuracy {shipped['accuracy']['value']:.3f}, escalation recall "
          f"{shipped['escalation_recall']['value']:.3f}, false alarms {shipped['false_alarm_rate']['value']:.3f}")
    for name, block in out["baselines"].items():
        rec = block["scores"]["escalation_recall"]
        diff = block["paired"]["escalation_recall"]
        print(f"  {name}: escalation recall {rec['value']:.3f}; shipped minus it {diff['diff']:+.3f} "
              f"[{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}]")
    print(f"Laptop vs cluster: passed {out['laptop_vs_cluster']['passed']}, "
          f"max diff {out['laptop_vs_cluster']['max_prob_diff']:.2e}")
    print(f"Leakage: {out['leakage']['n_flagged']} flagged. Errors: {out['n_errors']} "
          f"({out['failure_causes']['n_annotated']} tagged) in {args.errors.as_posix()}")
    if "phone" in out:
        print(f"Phone: passed {out['phone']['passed']}, median {out['phone']['median_s']:.4f} s, "
              f"p95 {out['phone']['p95_s']:.4f} s")
    if "against_run" in out:
        against = out["against_run"]
        acc = against["with_rules"]["accuracy"]
        print(f"Against {against['run']}, both with the rules: missed escalations {against['missed_with_rules']['this']} "
              f"vs {against['missed_with_rules']['baseline']}, severe {against['severe_with_rules']['this']}; accuracy "
              f"{acc['diff']:+.3f} [{acc['ci95'][0]:+.3f}, {acc['ci95'][1]:+.3f}]. "
              f"Safety gate (row 174): {'passed' if against['safety_gate']['passed'] else 'NOT passed'}")
    print(f"Written: {(args.run / 'report.json').as_posix()} and metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
