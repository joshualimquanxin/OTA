"""E4's scorer (docs/EVAL_HARNESS_DESIGN.md §9): the token budget, hits, MRR, the run folders and the decision."""
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from ota import runs
from ota.eval import keys, retrieval, stats, table
from ota.retrieval import search

REPO = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Stands in for all-MiniLM: a hashed bag of words, so texts sharing words are close."""

    name = "fake-bag-of-words"

    def encode(self, texts):
        rows = []
        for text in texts:
            row = np.zeros(4096)
            for word in text.lower().split():
                row[zlib.crc32(word.strip(".,!?;:").encode()) % 4096] += 1
            rows.append(row / (np.linalg.norm(row) or 1))
        return np.array(rows, dtype=np.float32)


class FakeReranker:
    name = "fake-reranker"

    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


def words(text):
    return len(text.split())


def piece(chunk_id, start, text, source_id="ifrc2025", country=None, section="Section"):
    return {"chunk_id": chunk_id, "source_id": source_id, "title": "T", "section": section, "char_start": start,
            "char_end": start + len(text), "country": country, "text": text}


PIECES = [
    piece("snake", 0, "snake bite keep still remove jewellery"),
    piece("cold", 100, "shivering person remove wet clothes warm slowly"),
    piece("water", 200, "drink water often treat surface water", source_id="atp3-50-21"),
    piece("np_only", 300, "tourniquet not for snake bite in nepal", source_id="np_snakebite_2019", country="NP"),
]
KEY = [
    {"id": "core-0001", "query": "snake bite what now", "country": "MY",
     "gold_evidence": [{"source_id": "ifrc2025", "section": "Section", "char_start": 5, "char_end": 20}]},
    {"id": "core-0002", "query": "shivering and wet clothes", "country": "JP",
     "gold_evidence": [{"source_id": "ifrc2025", "section": "Section", "char_start": 105, "char_end": 120}]},
    {"id": "core-0003", "query": "how often to drink water", "country": "NP",
     "gold_evidence": [{"source_id": "atp3-50-21", "section": "Section", "char_start": 205, "char_end": 220}]},
]


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def setup_files(tmp_path):
    """A small E4: two piece sizes, two methods, a token budget of 12 words."""
    processed = tmp_path / "processed"
    processed.mkdir()
    for size in (200, 400):
        write_lines(processed / f"chunks_{size}.jsonl", PIECES)
    key = tmp_path / "retrieval_gt.jsonl"
    write_lines(key, KEY)
    config = {
        "experiment": "E4", "baseline": "dense-400", "answer_key": str(key), "token_budget": 12,
        "sizes": [200, 400], "methods": ["bm25", "dense"], "extra_setups": {},
        "pieces_sha256": {size: runs.file_sha256(processed / f"chunks_{size}.jsonl") for size in (200, 400)},
        "margins": {"recall_at_budget": 0.05}, "budgets": {"retrieval_latency_p95_s": 2.0},
    }
    return {"config": config, "processed": processed, "key": key, "runs": tmp_path / "results" / "runs"}


def toy_index(setup):
    return search.Index(PIECES, FakeEmbedder(), reranker=FakeReranker())


def search_all(files, make_index=toy_index, config=None):
    return retrieval.search_setups(config or files["config"], runs_dir=files["runs"], pieces_dir=files["processed"],
                                   make_index=make_index, count_tokens=words, today="20261101", say=lambda line: None)


def lines_of(folder):
    return [json.loads(line) for line in (folder / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]


def metrics_of(folder):
    return json.loads((folder / "metrics.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------- the token budget
def test_pieces_are_kept_up_to_the_first_one_that_does_not_fit():
    assert retrieval.kept_count([500, 500, 300, 100], 1200) == 2


def test_a_piece_that_fills_the_budget_exactly_is_kept():
    assert retrieval.kept_count([700, 500, 1], 1200) == 2


def test_the_first_piece_is_kept_even_over_the_budget():
    assert retrieval.kept_count([1500, 10], 1200) == 1


def test_no_pieces_keeps_none():
    assert retrieval.kept_count([], 1200) == 0


# --------------------------------------------------------------------- hits
SPAN = [{"source_id": "ifrc2025", "section": "S", "char_start": 50, "char_end": 60}]


def result(source_id, start, end):
    return {"source_id": source_id, "char_start": start, "char_end": end}


def test_hit_rank_is_the_rank_of_the_first_kept_piece_on_the_gold_span():
    kept = [result("ifrc2025", 0, 40), result("ifrc2025", 45, 55), result("ifrc2025", 55, 90)]
    assert retrieval.hit_rank(kept, SPAN) == 2


def test_a_piece_from_another_source_is_no_hit():
    assert retrieval.hit_rank([result("wms_heat_2024", 45, 55)], SPAN) is None


def test_a_piece_that_only_touches_the_span_is_no_hit():
    assert retrieval.hit_rank([result("ifrc2025", 40, 50), result("ifrc2025", 60, 70)], SPAN) is None


# --------------------------------------------------------------------- the metrics
def test_recall_has_a_wilson_interval_and_mrr_a_bootstrap_one():
    values = {"recall_at_budget": {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}, "mrr": {"a": 1.0, "b": 0.5, "c": 0.0, "d": 0.0},
              "retrieval_latency_ms": {"a": 10.0, "b": 20.0, "c": 30.0, "d": 100.0},
              "retrieved_tokens": {"a": 1000.0, "b": 1100.0, "c": 1200.0, "d": 1100.0}}
    block = retrieval.metrics_block(values)
    expected = stats.wilson(2, 4)
    assert block["recall_at_budget"]["value"] == 0.5
    assert block["recall_at_budget"]["ci95"] == [expected.low, expected.high]
    assert block["recall_at_budget"]["ci_method"] == "wilson"
    assert block["mrr"]["value"] == 0.375 and block["mrr"]["ci_method"] == "bootstrap"
    assert block["retrieval_latency_ms"]["value"] == 40.0
    assert block["retrieval_latency_p95_ms"]["value"] == pytest.approx(stats.percentile([10, 20, 30, 100], 95))
    assert block["retrieved_tokens"]["value"] == 1100.0


def test_latency_counts_as_lower_is_better():
    assert {"retrieval_latency_ms", "retrieval_latency_p95_ms"} <= keys.LOWER_IS_BETTER


# --------------------------------------------------------------------- the decision
RULE = {"baseline": "dense-400", "margins": {"recall_at_budget": 0.05}, "budgets": {"retrieval_latency_p95_s": 2.0}}


def row(name, recall, p95_ms, paired=None):
    data = {"variant": name, "metrics": {"recall_at_budget": {"value": recall}, "retrieval_latency_p95_ms": {"value": p95_ms}}}
    if paired:
        data["paired_vs_baseline"] = {"metrics": {"recall_at_budget": paired}}
    return data


def names(rows):
    return [r["variant"] for r in rows]


def test_within_the_margin_of_the_best_the_faster_setup_comes_first():
    rows = [row("slow-best", 0.80, 900), row("fast-close", 0.78, 40), row("far", 0.70, 10)]
    assert names(retrieval.ranking(rows, RULE)) == ["fast-close", "slow-best", "far"]


def test_exactly_at_the_margin_is_still_a_tie():
    rows = [row("best", 0.80, 900), row("close", 0.75, 40)]
    assert names(retrieval.ranking(rows, RULE)) == ["close", "best"]


def test_outside_the_margin_recall_decides_the_order():
    rows = [row("fast-low", 0.60, 10), row("best", 0.80, 900), row("fast-mid", 0.70, 20)]
    assert names(retrieval.ranking(rows, RULE)) == ["best", "fast-mid", "fast-low"]


def test_a_setup_over_the_latency_budget_is_out_and_does_not_set_the_best():
    rows = [row("too-slow", 0.95, 2500), row("a", 0.70, 30), row("b", 0.68, 20)]
    assert names(retrieval.ranking(rows, RULE)) == ["b", "a"]


def test_a_setup_exactly_on_the_latency_budget_stays_in():
    assert names(retrieval.ranking([row("on-the-line", 0.70, 2000)], RULE)) == ["on-the-line"]


def test_the_verdict_names_the_winner_the_runner_up_and_the_setups_too_slow():
    paired = {"diff": 0.035, "ci95": [-0.012, 0.081], "n": 114}
    rows = [row("rerank-800", 0.90, 2600), row("rerank-400", 0.82, 900), row("hybrid-400", 0.80, 34, paired), row("dense-400", 0.70, 12)]
    text = retrieval.verdict(rows, RULE)
    assert text.startswith("E4: hybrid-400 wins")
    assert "80.0%" in text and "34 ms" in text
    assert "rerank-400" in text and "dense-400" in text and "rerank-800" in text
    assert "+3.5 points [-1.2, +8.1]" in text


def test_the_verdict_says_when_every_setup_is_too_slow():
    assert "no setup" in retrieval.verdict([row("a", 0.9, 3000), row("b", 0.8, 2500)], RULE)


def test_the_baseline_winning_is_said_plainly():
    text = retrieval.verdict([row("dense-400", 0.80, 12)], RULE)
    assert text.startswith("E4: dense-400 wins")
    assert "Against" not in text


# --------------------------------------------------------------------- the config
def test_the_setups_are_size_by_method_then_the_extras():
    config = {"sizes": [200, 400], "methods": ["bm25", "dense"],
              "extra_setups": {"dense-400-bge": {"method": "dense", "size": 400, "embedder": "BAAI/bge-small-en-v1.5"}}}
    found = retrieval.setups(config)
    assert [s.name for s in found] == ["bm25-200", "dense-200", "bm25-400", "dense-400", "dense-400-bge"]
    assert found[1].embedder == search.EMBEDDING_MODEL
    assert found[-1].embedder == "BAAI/bge-small-en-v1.5" and found[-1].size == 400


def test_the_real_config_has_the_thirteen_rows_and_pins_every_pieces_file():
    config = retrieval.load_config(REPO / "configs" / "eval_e4.yaml")
    assert len(retrieval.setups(config)) == 13
    assert config["baseline"] == "dense-400"
    assert sorted(config["pieces_sha256"]) == [200, 400, 800]
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in config["pieces_sha256"].values())


def test_a_baseline_that_is_not_a_setup_is_refused(tmp_path, setup_files):
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump({**setup_files["config"], "baseline": "dense-999"}), encoding="utf-8")
    with pytest.raises(retrieval.RetrievalError, match="dense-999"):
        retrieval.load_config(path)


def test_a_config_with_a_key_missing_is_refused(tmp_path):
    path = tmp_path / "eval.yaml"
    path.write_text("experiment: E4\n", encoding="utf-8")
    with pytest.raises(retrieval.RetrievalError, match="token_budget"):
        retrieval.load_config(path)


# --------------------------------------------------------------------- the pieces files
def test_a_pieces_file_that_is_not_the_pinned_one_is_refused(setup_files):
    write_lines(setup_files["processed"] / "chunks_400.jsonl", PIECES[:2])
    with pytest.raises(retrieval.RetrievalError, match="chunks_400.jsonl.*Drive"):
        retrieval.check_pieces(setup_files["config"], setup_files["processed"])


def test_a_missing_pieces_file_is_refused(setup_files):
    (setup_files["processed"] / "chunks_200.jsonl").unlink()
    with pytest.raises(retrieval.RetrievalError, match="chunks_200.jsonl.*Drive"):
        retrieval.check_pieces(setup_files["config"], setup_files["processed"])


def test_gold_outside_every_piece_is_found():
    lost = dict(KEY[0], id="core-0009", gold_evidence=[{"source_id": "ifrc2025", "section": "S", "char_start": 900, "char_end": 910}])
    assert retrieval.gold_outside([KEY[0], lost], PIECES) == ["core-0009"]


def test_gold_in_a_piece_the_country_filter_hides_is_found():
    hidden = dict(KEY[0], id="core-0009", gold_evidence=[{"source_id": "np_snakebite_2019", "section": "S", "char_start": 305, "char_end": 310}])
    assert retrieval.gold_outside([hidden], PIECES) == ["core-0009"]
    assert retrieval.gold_outside([dict(hidden, country="NP")], PIECES) == []


# --------------------------------------------------------------------- the search step
def test_every_setup_gets_a_run_folder_named_for_e4(setup_files):
    folders = search_all(setup_files)
    assert len(folders) == 4
    assert all(re.fullmatch(r"20261101_e4_[0-9a-f]{6}", folder.name) for folder in folders)
    config = yaml.safe_load((folders[3].parent / folders[3].name / "config.yaml").read_text(encoding="utf-8"))
    assert config["experiment"] == "e4"
    assert config["variant"] == "dense-400" and config["method"] == "dense" and config["piece_size"] == 400
    assert config["eval_set"] == "retrieval_gt"
    assert config["pieces_file"].endswith("chunks_400.jsonl")


def test_env_names_the_machine_and_the_data(setup_files):
    folder = search_all(setup_files)[3]
    env = (folder / "env.txt").read_text(encoding="utf-8")
    assert "hardware: " in env
    assert f"pieces_sha256: {setup_files['config']['pieces_sha256'][400]}" in env


def test_each_line_holds_the_ranked_pieces_with_their_token_counts(setup_files):
    lines = lines_of(search_all(setup_files)[3])
    assert [line["item_id"] for line in lines] == ["core-0001", "core-0002", "core-0003"]
    first = lines[0]
    assert first["variant"] == "dense-400" and first["query"] == KEY[0]["query"] and first["country"] == "MY"
    assert first["latency_ms"] >= 0
    assert first["retrieved"][0]["chunk_id"] == "snake"
    assert first["retrieved"][0]["tokens"] == words(PIECES[0]["text"])
    assert set(first["retrieved"][0]) == {"chunk_id", "source_id", "char_start", "char_end", "tokens"}


def test_the_outputs_never_hold_a_piece_s_text(setup_files):
    for folder in search_all(setup_files):
        assert "jewellery" not in (folder / "outputs.jsonl").read_text(encoding="utf-8")


def test_the_country_filter_applies(setup_files):
    lines = lines_of(search_all(setup_files)[3])
    ids = {line["item_id"]: {p["chunk_id"] for p in line["retrieved"]} for line in lines}
    assert "np_only" not in ids["core-0001"] and "np_only" in ids["core-0003"]


def test_one_warm_up_search_runs_before_the_timed_ones(setup_files):
    calls = []

    class CountingIndex(search.Index):
        def search(self, *args, **kwargs):
            calls.append(args)
            return super().search(*args, **kwargs)

    search_all(setup_files, make_index=lambda setup: CountingIndex(PIECES, FakeEmbedder()),
               config={**setup_files["config"], "sizes": [400], "methods": ["dense"]})
    assert len(calls) == len(KEY) + 1


def test_a_setup_already_searched_is_not_searched_again(setup_files):
    first = search_all(setup_files)

    def no_search(setup):
        raise AssertionError("searched again")

    assert search_all(setup_files, make_index=no_search) == first


def test_a_changed_answer_key_means_a_new_folder(setup_files):
    first = search_all(setup_files)
    write_lines(setup_files["key"], KEY[:2])
    second = search_all(setup_files)
    assert set(first).isdisjoint(second)


# --------------------------------------------------------------------- the scoring step
def test_metrics_json_is_in_the_console_s_form(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, setup_files["config"])
    data = metrics_of(folders[3])
    assert data["schema"] == "ota.metrics/v1"
    assert data["kind"] == "eval" and data["experiment"] == "E4" and data["variant"] == "dense-400"
    assert data["eval_set"] == "retrieval_gt" and data["n"] == 3
    assert data["hardware"]
    assert data["warnings"] == []
    assert {"recall_at_budget", "mrr", "retrieval_latency_ms", "retrieval_latency_p95_ms", "retrieved_tokens"} == set(data["metrics"])


def test_the_score_is_what_the_toy_search_found(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, setup_files["config"])
    assert metrics_of(folders[3])["metrics"]["recall_at_budget"]["value"] == 1.0
    assert metrics_of(folders[3])["metrics"]["mrr"]["value"] == 1.0


def test_only_the_pieces_inside_the_budget_can_hit(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, {**setup_files["config"], "token_budget": 1})  # one piece kept per question
    lines = lines_of(folders[3])
    assert {line["kept"] for line in lines} == {1}
    assert all(line["kept_tokens"] <= 7 for line in lines)


def test_a_miss_counts_zero_in_the_mrr(setup_files):
    write_lines(setup_files["key"], [dict(KEY[0], gold_evidence=KEY[2]["gold_evidence"]), KEY[1]])
    folders = search_all(setup_files)
    retrieval.report(folders, {**setup_files["config"], "token_budget": 1})
    assert metrics_of(folders[3])["metrics"]["mrr"]["value"] == 0.5
    assert lines_of(folders[3])[0]["hit_rank"] is None


def test_each_question_s_outcome_is_written_back(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, setup_files["config"])
    line = lines_of(folders[3])[0]
    assert line["kept"] >= 1 and line["kept_tokens"] <= 12 and line["hit_rank"] == 1


def test_setups_are_paired_against_the_baseline_and_the_baseline_is_not(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, setup_files["config"])
    base, other = metrics_of(folders[3]), metrics_of(folders[0])
    assert "paired_vs_baseline" not in base
    assert other["baseline"] == folders[3].name
    assert other["paired_vs_baseline"]["baseline"] == folders[3].name
    assert {"recall_at_budget", "mrr", "retrieval_latency_ms"} <= set(other["paired_vs_baseline"]["metrics"])


def test_gold_no_piece_holds_comes_up_as_a_warning(setup_files):
    folders = search_all(setup_files)
    write_lines(setup_files["key"], [KEY[0], KEY[1], dict(KEY[2], gold_evidence=[{"source_id": "wms_heat_2024", "section": "S", "char_start": 1, "char_end": 9}])])
    retrieval.report(folders, setup_files["config"])
    assert any("core-0003" in warning for warning in metrics_of(folders[3])["warnings"])


def test_scoring_again_after_a_key_fix_needs_no_search(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, setup_files["config"])
    wrong = dict(KEY[0], gold_evidence=[{"source_id": "ifrc2025", "section": "S", "char_start": 305, "char_end": 310}])
    write_lines(setup_files["key"], [wrong, KEY[1], KEY[2]])
    retrieval.report(folders, setup_files["config"])
    assert metrics_of(folders[3])["metrics"]["recall_at_budget"]["value"] == pytest.approx(2 / 3, abs=1e-4)


def test_a_question_dropped_from_the_key_just_leaves_the_score(setup_files):
    folders = search_all(setup_files)
    write_lines(setup_files["key"], KEY[:2])
    retrieval.report(folders, setup_files["config"])
    assert metrics_of(folders[3])["n"] == 2
    assert metrics_of(folders[3])["warnings"] == []


def test_a_question_with_new_wording_is_left_out_with_a_warning(setup_files):
    folders = search_all(setup_files)
    write_lines(setup_files["key"], [dict(KEY[0], query="reworded question"), KEY[1], KEY[2]])
    retrieval.report(folders, setup_files["config"])
    data = metrics_of(folders[3])
    assert data["n"] == 2
    assert any("core-0001" in warning for warning in data["warnings"])


def test_a_question_with_a_new_country_is_left_out_with_a_warning(setup_files):
    folders = search_all(setup_files)
    write_lines(setup_files["key"], [dict(KEY[0], country="NP"), KEY[1], KEY[2]])
    retrieval.report(folders, setup_files["config"])
    assert metrics_of(folders[3])["n"] == 2


def test_a_key_with_no_searched_question_is_refused(setup_files):
    folders = search_all(setup_files)
    write_lines(setup_files["key"], [dict(row, query="something else") for row in KEY])
    with pytest.raises(retrieval.RetrievalError, match="no question"):
        retrieval.report(folders, setup_files["config"])


# --------------------------------------------------------------------- the table
def test_the_table_shows_recall_as_a_percentage(setup_files):
    folders = search_all(setup_files)
    retrieval.report(folders, setup_files["config"])
    text = table.render_table([folder / "metrics.json" for folder in folders], judge_ok=False)
    assert "Table E4 (retrieval_gt, n = 3, 95% CI)" in text
    assert "| Variant | recall_at_budget | mrr | retrieval_latency_ms | retrieval_latency_p95_ms | retrieved_tokens |" in text
    assert "| dense-400 | 100.0% [" in text


# --------------------------------------------------------------------- the command
@pytest.fixture
def command(setup_files, tmp_path, monkeypatch):
    """main() with the toy index, and the config as a file."""
    path = tmp_path / "eval_e4.yaml"
    path.write_text(yaml.safe_dump(setup_files["config"]), encoding="utf-8")
    made = []

    def make(setup):
        made.append(setup.name)
        return toy_index(setup)

    monkeypatch.setattr(retrieval, "index_maker", lambda pieces_dir: make)
    monkeypatch.setattr(retrieval, "token_counter", lambda: words)
    args = ["--config", str(path), "--runs-dir", str(setup_files["runs"]), "--pieces-dir", str(setup_files["processed"])]
    return args, made


def test_the_command_prints_the_table_and_the_decision(command, capsys):
    args, _ = command
    assert retrieval.main(args) == 0
    out = capsys.readouterr().out
    assert "Table E4" in out
    assert "E4: " in out and " wins" in out


def test_the_command_writes_the_summary_next_to_the_runs(command, setup_files):
    args, _ = command
    retrieval.main(args)
    summary = (setup_files["runs"].parent / "e4_summary.md").read_text(encoding="utf-8")
    assert "Table E4" in summary and " wins" in summary


def test_stale_pieces_stop_the_command_before_any_search(command, setup_files, capsys):
    args, made = command
    write_lines(setup_files["processed"] / "chunks_200.jsonl", PIECES[:1])
    assert retrieval.main(args) == 2
    assert made == []
    assert "Drive" in capsys.readouterr().err


def test_rescore_uses_the_saved_searches(command, setup_files):
    args, made = command
    retrieval.main(args)
    made.clear()
    wrong = dict(KEY[0], gold_evidence=[{"source_id": "ifrc2025", "section": "S", "char_start": 305, "char_end": 310}])
    write_lines(setup_files["key"], [wrong, KEY[1], KEY[2]])
    assert retrieval.main([*args, "--rescore"]) == 0
    assert made == []
    folder = next(p for p in setup_files["runs"].iterdir() if yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8"))["variant"] == "dense-400")
    assert metrics_of(folder)["metrics"]["recall_at_budget"]["value"] == pytest.approx(2 / 3, abs=1e-4)


def test_rescore_does_not_need_the_pieces_files(command, setup_files):
    args, _ = command
    retrieval.main(args)
    for path in setup_files["processed"].iterdir():
        path.unlink()
    assert retrieval.main([*args, "--rescore"]) == 0


def test_rescore_says_when_a_setup_has_no_folder(command, setup_files, capsys):
    args, _ = command
    retrieval.main(args)
    for path in setup_files["runs"].glob("*"):
        if yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))["variant"] == "bm25-200":
            for name in path.iterdir():
                name.unlink()
            path.rmdir()
    assert retrieval.main([*args, "--rescore"]) == 2
    assert "bm25-200" in capsys.readouterr().err


def test_rescore_refuses_two_folders_for_one_setup(command, setup_files, capsys):
    args, _ = command
    retrieval.main(args)
    write_lines(setup_files["key"], KEY[:2])  # a new key makes new folders next to the old ones
    retrieval.main(args)
    assert retrieval.main([*args, "--rescore"]) == 2
    assert "2 folders for bm25-200" in capsys.readouterr().err


def test_a_missing_answer_key_is_one_sentence(command, setup_files, capsys):
    args, _ = command
    setup_files["key"].unlink()
    assert retrieval.main(args) == 2
    assert "retrieval_gt.jsonl" in capsys.readouterr().err


# --------------------------------------------------------------------- the models run on the CPU
def test_the_real_index_maker_keeps_the_models_on_the_cpu(setup_files, monkeypatch):
    seen = {}

    class Recording(FakeEmbedder):
        def __init__(self, name=search.EMBEDDING_MODEL, device=None):
            seen["embedder"] = device

    class RecordingReranker(FakeReranker):
        def __init__(self, name=search.RERANK_MODEL, device=None):
            seen["reranker"] = device

    monkeypatch.setattr(search, "Embedder", Recording)
    monkeypatch.setattr(search, "Reranker", RecordingReranker)
    monkeypatch.setattr(search.Index, "build", classmethod(lambda cls, path, embedder, reranker=None: toy_index(None)))
    make = retrieval.index_maker(setup_files["processed"])
    make(retrieval.Setup("rerank-400", "rerank", 400))
    assert seen == {"embedder": "cpu", "reranker": "cpu"}
