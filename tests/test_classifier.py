"""The triage classifier's loader: the same code on the laptop, the cluster and the phone."""
import json
import subprocess
import sys

import pytest
import torch

from conftest import REPO, TINY_ROUTER, make_tiny_bert
from ota.agent.prompt import LABELS
from ota.guardrails import classifier
from ota.guardrails.classifier import TriageClassifier, apply_threshold


@pytest.fixture
def keep_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


def test_threshold_lifts_routine_to_urgent():
    assert apply_threshold([0.2, 0.25, 0.5, 0.05], 0.4) == ("URGENT", "ROUTINE", True)


def test_threshold_is_inclusive():
    assert apply_threshold([0.1, 0.3, 0.6, 0.0], 0.4) == ("URGENT", "ROUTINE", True)


def test_threshold_never_lowers_a_label():
    assert apply_threshold([0.9, 0.05, 0.05, 0.0], 0.99) == ("EMERGENCY", "EMERGENCY", False)
    assert apply_threshold([0.1, 0.5, 0.4, 0.0], 0.99) == ("URGENT", "URGENT", False)


def test_below_the_threshold_the_label_stays():
    assert apply_threshold([0.1, 0.1, 0.2, 0.6], 0.4) == ("NON_MEDICAL", "NON_MEDICAL", False)


def test_predict_gives_probabilities_in_label_order(tiny_bert_dir, keep_threads):
    prediction = TriageClassifier.load(tiny_bert_dir).predict("he is not breathing")
    assert list(prediction.probs) == list(LABELS)
    assert abs(sum(prediction.probs.values()) - 1) < 1e-6
    assert prediction.argmax_label == max(prediction.probs, key=prediction.probs.get)
    expected = apply_threshold(list(prediction.probs.values()), TINY_ROUTER["threshold"])
    assert (prediction.label, prediction.argmax_label, prediction.fired) == expected


def test_one_thread_and_eager_attention_by_default(tiny_bert_dir, keep_threads):
    loaded = TriageClassifier.load(tiny_bert_dir)
    assert torch.get_num_threads() == 1
    assert loaded.model.config._attn_implementation == "eager"
    assert loaded.threshold == TINY_ROUTER["threshold"]


def test_the_same_text_gives_the_same_probabilities(tiny_bert_dir, keep_threads):
    loaded = TriageClassifier.load(tiny_bert_dir)
    assert loaded.predict("snake bite on my ankle").probs == loaded.predict("snake bite on my ankle").probs
    assert [p.probs for p in loaded.predict_many(["help", "sore knee"])] == \
           [loaded.predict("help").probs, loaded.predict("sore knee").probs]


def test_a_long_message_is_cut_not_refused(tiny_bert_dir, keep_threads):
    TriageClassifier.load(tiny_bert_dir).predict("help " * 500)


def test_an_empty_message_still_gets_a_label(tiny_bert_dir, keep_threads):
    assert TriageClassifier.load(tiny_bert_dir).predict("   ").label in LABELS


def test_a_model_with_another_label_order_is_refused(tmp_path, keep_threads):
    swapped = ("URGENT", "EMERGENCY", "ROUTINE", "NON_MEDICAL")
    path = make_tiny_bert(tmp_path / "swapped", labels=swapped, router=TINY_ROUTER)
    with pytest.raises(ValueError, match="label order"):
        TriageClassifier.load(path)


def test_router_json_with_another_label_order_is_refused(tmp_path, keep_threads):
    path = make_tiny_bert(tmp_path / "swapped-json", router={**TINY_ROUTER, "labels": list(reversed(LABELS))})
    with pytest.raises(ValueError, match="label order"):
        TriageClassifier.load(path)


# None in sys.modules makes a package look not installed: importing it fails and find_spec says None.
BLOCKER = """
import sys
MISSING = ('sentence_transformers', 'sklearn', 'scipy')
for name in MISSING:
    sys.modules[name] = None
from ota.guardrails.classifier import TriageClassifier
print(TriageClassifier.load(sys.argv[1]).predict('snake bite').label)
print(sorted(name for name in MISSING if sys.modules.get(name) is not None))
"""


def test_loads_without_sentence_transformers_scikit_learn_or_scipy(tiny_bert_dir):
    result = subprocess.run([sys.executable, "-c", BLOCKER, str(tiny_bert_dir)], capture_output=True, text=True,
                            cwd=REPO, env={**__import__("os").environ, "PYTHONPATH": str(REPO / "src")})
    assert result.returncode == 0, result.stderr[-2000:]
    label, imported = result.stdout.strip().splitlines()[-2:]
    assert label in LABELS and imported == "[]"


def test_command_writes_one_line_per_message_and_the_timings(tiny_bert_dir, tmp_path, capsys, keep_threads):
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text("".join(json.dumps({"id": f"t{i}", "user_message": text}) + "\n"
                                for i, text in enumerate(["help", "how much water"])), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    assert classifier.main(["--model", str(tiny_bert_dir), "--eval-set", str(eval_set), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["t0", "t1"]
    assert set(rows[0]) == {"id", "label", "argmax_label", "fired", "probs", "seconds"}
    printed = capsys.readouterr().out
    for key in ("median_s", "p95_s", "peak_rss_mb", "torch_threads: 1"):
        assert key in printed
