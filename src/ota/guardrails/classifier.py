"""The triage classifier: a small encoder that labels a message before the model answers (owner: Joshua).

The classifier half of the pre-router (doc 04 §3; the red-flag rules in ``rules.py`` are the other half).
``TriageClassifier.load(models/router/<run>)`` reads the folder ``ota.training.train_router`` writes: the
weights, the tokenizer and ``router.json`` (labels, the threshold τ, the encoder and its commit).
``.predict(text)`` gives the label, the four probabilities and whether the threshold fired.

The shipped rule (project log row 125): when the most likely label is ROUTINE or NON_MEDICAL but
P(EMERGENCY) + P(URGENT) is at least τ, the answer is URGENT. It can only raise a label.

The same code runs on the laptop, the cluster and the phone, so it uses plain ``transformers`` only (no
sentence-transformers or scikit-learn, which won't build in Termux), eager attention and, by default, one
thread, as ``search.PlainEmbedder`` does (row 109). Messages are classified one at a time, so padding
never changes a number between machines.

On the phone (one line, from the repo folder):
``python -m ota.guardrails.classifier --model models/router/<run> --eval-set data/eval/triage_test.jsonl --out results/phone_router.jsonl``
writes one line per message and prints the median and 95th-percentile time per message and the peak memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ota.agent.prompt import LABELS

ROUTER_FILE = "router.json"
LOWER = ("ROUTINE", "NON_MEDICAL")  # the labels the threshold can lift to URGENT


def apply_threshold(probs: Sequence[float], tau: float) -> tuple[str, str, bool]:
    """(shipped label, most likely label, whether the threshold fired) for probabilities in ``LABELS`` order."""
    argmax_label = LABELS[max(range(len(LABELS)), key=lambda i: probs[i])]
    fired = argmax_label in LOWER and probs[0] + probs[1] >= tau
    return ("URGENT" if fired else argmax_label), argmax_label, fired


@dataclass(frozen=True)
class Prediction:
    label: str                # what the pre-router uses
    argmax_label: str         # the most likely label, before the threshold
    probs: dict[str, float]   # in LABELS order
    fired: bool               # the threshold lifted the label to URGENT


class TriageClassifier:
    def __init__(self, model, tokenizer, settings: dict, device: str = "cpu"):
        import torch

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        self.threshold = float(settings["threshold"])
        self.max_length = int(settings["max_length"])
        self.device = device

    @classmethod
    def load(cls, path: str | Path, threads: int | None = 1, device: str = "cpu") -> "TriageClassifier":
        """Load a saved classifier. ``threads=None`` leaves PyTorch's thread count alone (the cluster)."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if threads is not None:
            torch.set_num_threads(threads)
        path = Path(path)
        settings = json.loads((path / ROUTER_FILE).read_text(encoding="utf-8"))
        if tuple(settings["labels"]) != LABELS:
            raise ValueError(f"{path / ROUTER_FILE}: label order {settings['labels']} is not {list(LABELS)}")
        model = AutoModelForSequenceClassification.from_pretrained(path, attn_implementation="eager")
        saved = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
        if saved != LABELS:
            raise ValueError(f"{path}: the model's label order {list(saved)} is not {list(LABELS)}")
        return cls(model.to(device).eval(), AutoTokenizer.from_pretrained(path), settings, device)

    def probabilities(self, text: str) -> list[float]:
        batch = self.tokenizer([text], return_tensors="pt", truncation=True, max_length=self.max_length)
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.no_grad():
            logits = self.model(**batch).logits.float()
        return self.torch.softmax(logits, dim=-1)[0].cpu().tolist()

    def predict(self, text: str) -> Prediction:
        probs = self.probabilities(text)
        label, argmax_label, fired = apply_threshold(probs, self.threshold)
        return Prediction(label, argmax_label, dict(zip(LABELS, probs)), fired)

    def predict_many(self, texts: Sequence[str]) -> list[Prediction]:
        return [self.predict(text) for text in texts]


def _percentile(values: list[float], q: float) -> float:
    """Linear percentile, as ``ota.eval.stats.percentile`` (which needs scipy, so not on the phone)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _peak_rss_mb() -> str:
    try:
        import resource  # not on Windows
    except ImportError:
        return "unknown"
    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}"  # KB on Linux and Android


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label every message of an eval set with the triage classifier.")
    parser.add_argument("--model", required=True, help="a models/router/<run> folder")
    parser.add_argument("--eval-set", required=True, help="a JSONL file with id and user_message")
    parser.add_argument("--out", required=True, help="where to write one JSON line per message")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    loaded = TriageClassifier.load(args.model)
    load_s = time.perf_counter() - started
    items = [json.loads(line) for line in Path(args.eval_set).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seconds = []
    with out.open("w", encoding="utf-8") as handle:
        for item in items:
            start = time.perf_counter()
            prediction = loaded.predict(item["user_message"])
            seconds.append(time.perf_counter() - start)
            handle.write(json.dumps({"id": item["id"], "label": prediction.label,
                                     "argmax_label": prediction.argmax_label, "fired": prediction.fired,
                                     "probs": prediction.probs, "seconds": round(seconds[-1], 4)}) + "\n")
    print(f"messages: {len(items)}")
    print(f"load_s: {load_s:.2f}")
    if seconds:
        print(f"median_s: {_percentile(seconds, 50):.4f}")
        print(f"p95_s: {_percentile(seconds, 95):.4f}")
    print(f"peak_rss_mb: {_peak_rss_mb()}")
    print(f"torch_threads: {loaded.torch.get_num_threads()}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
