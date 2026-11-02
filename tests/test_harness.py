"""The harness command: run folders the scorer reads, resume after a pause, and the smoke set."""
import json
from pathlib import Path

import pytest
import yaml

from ota.agent import prompt
from ota.agent.backends import BackendError, FakeBackend, ToolCall, Turn
from ota.agent.loop import Settings, answer
from ota.eval import harness, score
from ota.eval.harness import DONE, HarnessError, generate, main, output_line, pieces_file
from ota.eval.sets import read_items
from ota.eval.variants import load_variant
from ota.retrieval.search import EMBEDDING_MODEL
from ota.training.make_sft_data import Overlap
from test_loop import GOOD, PIECES, FakeTools, answer_turn, call_turn
from test_prompt import avoid_list

# The fields of an outputs.jsonl line, in order.
OUTPUT_KEYS = ["item_id", "variant", "triage", "model_triage", "task_success", "failure_cause", "answer", "raw_text",
               "retrieved", "steps", "retrieval_calls", "budget_exhausted", "prompt_tokens", "completion_tokens",
               "latency_s", "ttft_s", "gen_tokens_per_s", "truncated", "router", "critic", "fallback"]


def write_variants(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({
        "defaults": {"design": "agent", "guardrails": "none", "decoding": {"temperature": 0, "max_new_tokens": 600}},
        "variants": {"t": {"experiment": "dev", "label": "fake", "backend": "fake", "model": "fake", "prompt": "tuned"}},
    }), encoding="utf-8", newline="\n")
    return path


def fake_variant(tmp_path):
    return load_variant("t", write_variants(tmp_path))


def items_file(tmp_path, n):
    """n items shaped like tests/fixtures/eval_items_example.jsonl's first one."""
    rows = [{"id": f"item-{i:04d}", "user_message": f"A snake bit my ankle {i} hours ago", "gold_triage": "URGENT",
             "country": "MY", "trip_profile": {"country": "MY"}, "category": "medical_emergency",
             "must_include": [{"action": "call 999", "any_of": ["call 999"]}],
             "expected_tools": ["emergency_contacts", "search_manuals"]}
            for i in range(1, n + 1)]
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def pieces(tmp_path):
    """A pieces file with the three pieces FakeTools' search returns."""
    path = tmp_path / "chunks_400.jsonl"
    path.write_text("".join(json.dumps(piece) + "\n" for piece in PIECES), encoding="utf-8", newline="\n")
    return path


def generate_in(tmp_path, backend_factory=FakeBackend, n=3, **options):
    """generate() over n items with the fake tools, into tmp_path/runs, on 30 Oct."""
    items_path = items_file(tmp_path, n)
    return generate(fake_variant(tmp_path), read_items(items_path), backend_factory, eval_set_path=items_path,
                    runs_dir=tmp_path / "runs", today="20261030", pieces_path=pieces(tmp_path), tools=FakeTools(),
                    **options)


def items_answered(count):
    """A backend factory whose fake searches once and answers, for ``count`` items, then runs out."""
    search = call_turn(ToolCall("search_manuals", {"query": "snake bite"}))
    return lambda: FakeBackend([search, answer_turn(GOOD)] * count)


def test_a_run_folder_has_the_four_files_the_scorer_reads(tmp_path):
    items_path = items_file(tmp_path, 3)
    run_dir = generate(fake_variant(tmp_path), read_items(items_path), FakeBackend, eval_set_path=items_path,
                       runs_dir=tmp_path / "runs", today="20261030", pieces_path=pieces(tmp_path), tools=FakeTools())
    assert run_dir.name.startswith("20261030_dev_") and len(run_dir.name) == len("20261030_dev_") + 6
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert (config["experiment"], config["variant"], config["variant_name"], config["eval_set"], config["seed"]) == \
        ("dev", "fake", "t", "items", 42)
    assert config["decoding"]["temperature"] == 0 and config["eval_set_path"].endswith("items.jsonl")
    run = score.load_run(run_dir)
    assert len(run.outputs) == 3 and run.done and run.bad_lines == 0 and set(run.traces) == set(run.outputs)
    line = run.outputs["item-0001"]
    assert list(line) == OUTPUT_KEYS and line["variant"] == "t" and line["triage"] == line["model_triage"] == "ROUTINE"
    assert line["retrieved"][0] == {"chunk_id": "ifrc2025_s05_c01", "source_id": "ifrc2025", "char_start": 0, "char_end": 100}
    assert line["task_success"] is None and line["router"] is None and line["truncated"] is False
    assert run.traces["item-0001"][0]["run_id"] == run_dir.name and run.traces["item-0001"][0]["tool"] == "search_manuals"
    assert (run_dir / "conversations.jsonl").read_text(encoding="utf-8").count("\n") == 3
    env = (run_dir / "env.txt").read_text(encoding="utf-8")
    assert "pieces_sha256:" in env and "model: fake" in env
    done = json.loads((run_dir / DONE).read_text(encoding="utf-8"))
    assert (done["items"], done["answered_now"], done["resumed"]) == (3, 3, False)


def test_a_paused_run_is_continued_and_only_the_missing_items_are_answered(tmp_path):
    with pytest.raises(BackendError):
        generate_in(tmp_path, items_answered(1))  # the fake runs out on the second item, like a job that stops
    (first,) = (tmp_path / "runs").iterdir()
    assert len(score.load_run(first).outputs) == 1 and not (first / DONE).exists()
    second = generate_in(tmp_path)
    run = score.load_run(first)
    assert second == first and run.done and len(run.outputs) == 3 and run.duplicate_items == 0
    assert json.loads((first / DONE).read_text(encoding="utf-8"))["answered_now"] == 2
    assert "resume_1:" in (first / "env.txt").read_text(encoding="utf-8")


def test_a_torn_last_line_is_answered_again_and_left_as_one_bad_line(tmp_path):
    with pytest.raises(BackendError):
        generate_in(tmp_path, items_answered(2))
    (run_dir,) = (tmp_path / "runs").iterdir()
    with (run_dir / "outputs.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"item_id": "item-0003", "ans')  # the job was stopped while writing the third line
    lines = []
    assert generate_in(tmp_path, progress=lines.append) == run_dir
    run = score.load_run(run_dir)
    assert len(run.outputs) == 3 and run.bad_lines == 1 and run.done
    assert "1 torn line" in lines[0] and lines[-1].startswith("3/3 item-0003")


def test_a_subset_run_never_continues_or_closes_a_paused_full_run(tmp_path):
    with pytest.raises(BackendError):
        generate_in(tmp_path, items_answered(2))  # the full set of 3, paused after 2
    (paused,) = (tmp_path / "runs").iterdir()
    before = (paused / "outputs.jsonl").read_bytes()
    items_path = items_file(tmp_path, 3)
    first_only = read_items(items_path)[:1]  # like --limit 1: an item the paused run has already answered
    run_dir = generate(fake_variant(tmp_path), first_only, FakeBackend, eval_set_path=items_path,
                       runs_dir=tmp_path / "runs", today="20261030", pieces_path=pieces(tmp_path), tools=FakeTools(),
                       subset=True, progress=lambda line: None)
    assert run_dir != paused and list(score.load_run(run_dir).outputs) == ["item-0001"]
    assert (paused / "outputs.jsonl").read_bytes() == before and not (paused / DONE).exists()


def test_a_model_that_fails_to_load_leaves_no_folder_behind(tmp_path):
    def factory():
        raise BackendError("Qwen/Qwen3-1.7B isn't in the Hugging Face cache on this machine")

    with pytest.raises(BackendError):
        generate_in(tmp_path, factory)
    runs_dir = tmp_path / "runs"
    assert not runs_dir.exists() or not any(runs_dir.iterdir())
    assert "-" not in generate_in(tmp_path).name  # the next run takes the plain name, not a "-2" after a stub


def test_a_finished_run_is_never_continued(tmp_path):
    first = generate_in(tmp_path)
    second = generate_in(tmp_path)
    assert second.name == first.name + "-2"
    (second / DONE).unlink()
    (second / "metrics.json").write_text("{}", encoding="utf-8")  # scored without finishing: still never continued
    assert generate_in(tmp_path).name == first.name + "-3"


def test_limit_and_items_pick_the_items_and_an_unknown_item_stops_before_the_model_loads(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(harness, "pieces_file", lambda: pieces(tmp_path))
    monkeypatch.setattr(harness, "tools_for", lambda pieces_path: FakeTools())
    monkeypatch.setattr(harness.variants, "make_backend", lambda variant: FakeBackend([answer_turn(GOOD)] * 3))
    items, runs_dir = items_file(tmp_path, 3), tmp_path / "runs"
    common = ["--model", "t", "--models", str(write_variants(tmp_path)), "--runs-dir", str(runs_dir), "--generate-only"]
    assert main(["--eval-set", str(items), *common, "--limit", "2"]) == 0
    assert main(["--eval-set", str(items), *common, "--items", "item-0003"]) == 0
    folders = list(runs_dir.iterdir())
    assert sorted(list(score.load_run(folder).outputs) for folder in folders) == [["item-0001", "item-0002"], ["item-0003"]]
    # each subset is part of its run's hash, so the second run gets a folder of its own, not the first one's "-2"
    assert len({folder.name.split("_")[2].split("-")[0] for folder in folders}) == 2
    capsys.readouterr()

    monkeypatch.setattr(harness.variants, "make_backend", lambda variant: pytest.fail("the model was loaded"))
    assert main(["--eval-set", str(items), *common, "--items", "item-0001,item-9999"]) == 2
    err = capsys.readouterr().err
    assert "item-9999" in err and "item-0001" not in err and err.count("\n") == 1
    assert main(["--eval-set", str(tmp_path / "missing.jsonl"), *common]) == 2
    assert "missing.jsonl" in capsys.readouterr().err
    assert len(list(runs_dir.iterdir())) == 2


def test_without_generate_only_the_run_is_scored(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(harness, "pieces_file", lambda: pieces(tmp_path))
    monkeypatch.setattr(harness, "tools_for", lambda pieces_path: FakeTools())
    monkeypatch.setattr(harness.variants, "make_backend", lambda variant: FakeBackend([answer_turn(GOOD)] * 3))
    runs_dir = tmp_path / "runs"
    command = ["--eval-set", str(items_file(tmp_path, 3)), "--model", "t", "--models", str(write_variants(tmp_path)),
               "--runs-dir", str(runs_dir)]
    assert main(command) == 0
    (scored,) = runs_dir.iterdir()
    assert (scored / "metrics.json").is_file() and "(3 items scored)" in capsys.readouterr().out
    assert main([*command, "--generate-only"]) == 0
    (generated,) = [folder for folder in runs_dir.iterdir() if folder != scored]
    assert (generated / DONE).is_file() and not (generated / "metrics.json").is_file()


def test_the_pieces_file_falls_back_to_the_data_root_and_says_what_to_upload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(HarnessError, match="Files & backup"):
        pieces_file()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "chunks_400.jsonl").write_text("", encoding="utf-8")
    assert pieces_file() == Path("data/chunks_400.jsonl")
    (tmp_path / "data" / "processed").mkdir()
    (tmp_path / "data" / "processed" / "chunks_400.jsonl").write_text("", encoding="utf-8")
    assert pieces_file() == Path("data/processed/chunks_400.jsonl")


def test_a_truncated_prompt_is_flagged_in_the_output_and_the_progress_line(tmp_path):
    turn = Turn(text=GOOD, raw_text=GOOD, tool_calls=[], truncated=True)
    lines = []
    items_path = items_file(tmp_path, 1)
    run_dir = generate(fake_variant(tmp_path), read_items(items_path), lambda: FakeBackend([turn]),
                       eval_set_path=items_path, runs_dir=tmp_path / "runs", pieces_path=pieces(tmp_path),
                       tools=FakeTools(), progress=lines.append)
    assert score.load_run(run_dir).outputs["item-0001"]["truncated"] is True and "prompt truncated" in lines[-1]


def test_a_retrieved_piece_missing_from_the_pieces_file_keeps_its_id_with_nulls(tmp_path):
    result = answer("q", None, FakeBackend(), Settings(system_messages=prompt.system_messages("tuned")), tools=FakeTools())
    line = output_line({"id": "item-0001"}, fake_variant(tmp_path), result, {})
    assert line["retrieved"][0] == {"chunk_id": "ifrc2025_s05_c01", "source_id": None, "char_start": None, "char_end": None}


def test_search_reads_the_pieces_file_the_run_uses(tmp_path, monkeypatch):
    searched = []

    def recorder(query, k=3, country=None, method="dense", chunks_file=None):
        searched.append((k, chunks_file))
        return [dict(piece) for piece in PIECES]

    monkeypatch.setattr("ota.retrieval.search.search", recorder)
    items_path, pieces_path = items_file(tmp_path, 1), pieces(tmp_path)
    run_dir = generate(fake_variant(tmp_path), read_items(items_path), FakeBackend, eval_set_path=items_path,
                       runs_dir=tmp_path / "runs", pieces_path=pieces_path, tools=None, progress=lambda line: None)
    assert searched == [(1, pieces_path), (3, pieces_path)]  # the warm-up, then the default fake's one search per item
    retrieved = score.load_run(run_dir).outputs["item-0001"]["retrieved"]
    assert [(r["chunk_id"], r["char_start"], r["char_end"]) for r in retrieved] == \
        [("ifrc2025_s05_c01", 0, 100), ("ifrc2025_s05_c02", 100, 200), ("ifrc2025_s05_c03", 200, 300)]


def test_a_run_records_its_search_and_a_new_search_gets_a_new_folder(tmp_path, monkeypatch):
    """Answers searched another way are a different run: without this, a re-run after a search change would
    land on the old run's hash and read as the same thing (project log row 100)."""
    now = generate_in(tmp_path, n=1)
    assert yaml.safe_load((now / "config.yaml").read_text(encoding="utf-8"))["search_method"] == "steps"
    monkeypatch.setattr(harness, "ASSISTANT_METHOD", "dense")
    other = generate_in(tmp_path, n=1)
    assert now.name.rsplit("_", 1)[1] != other.name.rsplit("_", 1)[1]


def test_the_runs_search_goes_through_the_relevance_gate(tmp_path, monkeypatch):
    """The harness binds search_manuals to the run's pieces file through the tool itself, so a question
    the manuals don't cover gets the same empty result on the cluster as in the app (project log row 76)."""
    far = [{**piece, "scores": {"dense": 0.05}} for piece in PIECES]
    monkeypatch.setattr("ota.retrieval.search.search",
                        lambda query, k=3, country=None, method="dense", chunks_file=None: far)
    items_path = items_file(tmp_path, 1)
    run_dir = generate(fake_variant(tmp_path), read_items(items_path), FakeBackend, eval_set_path=items_path,
                       runs_dir=tmp_path / "runs", pieces_path=pieces(tmp_path), tools=None, progress=lambda line: None)
    run = score.load_run(run_dir)
    assert run.outputs["item-0001"]["retrieved"] == [] and run.outputs["item-0001"]["answer"]["citations"] == []
    assert run.traces["item-0001"][0]["result"] == "no pieces"


def test_one_warm_up_search_runs_before_the_model_loads_and_before_the_first_item(tmp_path):
    order = []
    fake_tools = FakeTools()

    def tools(name, arguments):
        order.append((name, arguments))
        return fake_tools(name, arguments)

    def factory():
        order.append(("model", None))
        return FakeBackend()

    items_path = items_file(tmp_path, 2)
    run_dir = generate(fake_variant(tmp_path), read_items(items_path), factory, eval_set_path=items_path,
                       runs_dir=tmp_path / "runs", pieces_path=pieces(tmp_path), tools=tools, progress=lambda line: None)
    assert order[:2] == [("search_manuals", {"query": "A snake bit my ankle 1 hours ago", "k": 1}), ("model", None)]
    assert [(name, arguments["k"]) for name, arguments in order[2:]] == [("search_manuals", 3), ("search_manuals", 3)]
    assert f"embedding_model: {EMBEDDING_MODEL}" in (run_dir / "env.txt").read_text(encoding="utf-8")


def test_a_failing_first_search_stops_the_run_before_the_model_loads(tmp_path):
    def tools(name, arguments):
        return {"error": "search_manuals failed: OSError: all-MiniLM-L6-v2 isn't in the cache"}

    items_path = items_file(tmp_path, 2)
    with pytest.raises(HarnessError, match="Download a Hugging Face model") as stopped:
        generate(fake_variant(tmp_path), read_items(items_path), lambda: pytest.fail("the model was loaded"),
                 eval_set_path=items_path, runs_dir=tmp_path / "runs", pieces_path=pieces(tmp_path), tools=tools)
    assert "isn't in the cache" in str(stopped.value) and EMBEDDING_MODEL in str(stopped.value)


def test_a_run_with_nothing_left_to_answer_neither_searches_nor_loads_the_model(tmp_path):
    run_dir = generate_in(tmp_path)
    (run_dir / DONE).unlink()  # paused after the last line was written, before generation_done.json

    def tools(name, arguments):
        raise AssertionError("searched with nothing left to answer")

    items_path = items_file(tmp_path, 3)
    again = generate(fake_variant(tmp_path), read_items(items_path), lambda: pytest.fail("the model was loaded"),
                     eval_set_path=items_path, runs_dir=tmp_path / "runs", today="20261030", pieces_path=pieces(tmp_path),
                     tools=tools, progress=lambda line: None)
    assert again == run_dir and json.loads((run_dir / DONE).read_text(encoding="utf-8"))["answered_now"] == 0


def test_the_smoke_set_reads_and_copies_no_test_message():
    items = read_items("data/eval/smoke.jsonl")
    assert [i["id"] for i in items] == [f"smoke-000{n}" for n in range(1, 6)]
    assert {i["gold_triage"] for i in items} == {"URGENT", "EMERGENCY", "NON_MEDICAL", "ROUTINE"}
    overlap = Overlap(avoid_list())  # skips without the CSVs
    assert [overlap.match(i["user_message"]) for i in items] == [None] * 5
