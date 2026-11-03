"""Run folders: naming, which run --resume auto continues, and the files that mark a run."""
import json
import re

import pytest

from ota import runs

TODAY = "20261025"


def make_run(runs_dir, name, checkpoints=(), half_saved=(), finished=False):
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    for step in checkpoints:
        ckpt = run_dir / "checkpoints" / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_model.safetensors").write_bytes(b"weights")
        (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    for step in half_saved:  # the job stopped while saving: weights written, trainer_state.json not yet
        ckpt = run_dir / "checkpoints" / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_model.safetensors").write_bytes(b"weights")
    if finished:
        (run_dir / "metrics.json").write_text("{}")
    return run_dir


# --- the hash in a run's name ----------------------------------------------------------------------


def test_hash_ignores_key_order(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text('{"id": 1}\n')
    a = runs.run_hash({"seed": 42, "train": {"lr": 2e-4, "epochs": 3}}, [data])
    b = runs.run_hash({"train": {"epochs": 3, "lr": 2e-4}, "seed": 42}, [data])
    assert a == b


def test_hash_changes_when_a_setting_changes(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text('{"id": 1}\n')
    assert runs.run_hash({"seed": 42}, [data]) != runs.run_hash({"seed": 43}, [data])


def test_hash_changes_when_the_data_changes(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text('{"id": 1}\n')
    before = runs.run_hash({"seed": 42}, [data])
    data.write_text('{"id": 2}\n')
    assert runs.run_hash({"seed": 42}, [data]) != before


# --- which run a job uses ---------------------------------------------------------------------------


def test_new_run_is_named_by_day_experiment_and_hash(tmp_path):
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == tmp_path / "20261025_smoke_abc123"
    assert choice.resume_from is None


def test_continues_from_the_newest_complete_checkpoint(tmp_path):
    run_dir = make_run(tmp_path, "20261025_smoke_abc123", checkpoints=[5, 10])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == run_dir
    assert choice.resume_from == run_dir / "checkpoints" / "checkpoint-10"


def test_half_saved_checkpoint_is_skipped_but_not_deleted(tmp_path):
    """Hugging Face rewrites that folder when training gets back to its step. Deleting it
    could pull files from under another job that is still writing it."""
    run_dir = make_run(tmp_path, "20261025_smoke_abc123", checkpoints=[5], half_saved=[10])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.resume_from == run_dir / "checkpoints" / "checkpoint-5"
    assert choice.skipped == [run_dir / "checkpoints" / "checkpoint-10"]
    assert (run_dir / "checkpoints" / "checkpoint-10" / "adapter_model.safetensors").exists()


def test_checkpoint_with_unreadable_trainer_state_does_not_count(tmp_path):
    run_dir = make_run(tmp_path, "20261025_smoke_abc123", checkpoints=[5, 10])
    (run_dir / "checkpoints" / "checkpoint-10" / "trainer_state.json").write_text('{"global_st')
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.resume_from == run_dir / "checkpoints" / "checkpoint-5"


def test_finished_run_is_never_continued(tmp_path):
    make_run(tmp_path, "20261025_smoke_abc123", checkpoints=[5, 10], finished=True)
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == tmp_path / "20261025_smoke_abc123-2"
    assert choice.resume_from is None


def test_run_without_a_checkpoint_is_left_alone(tmp_path):
    make_run(tmp_path, "20261025_smoke_abc123", half_saved=[5])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == tmp_path / "20261025_smoke_abc123-2"
    assert choice.resume_from is None
    assert (tmp_path / "20261025_smoke_abc123" / "checkpoints" / "checkpoint-5").exists()


def test_continues_a_run_started_on_an_earlier_day(tmp_path):
    run_dir = make_run(tmp_path, "20261024_smoke_abc123", checkpoints=[30])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == run_dir
    assert choice.resume_from == run_dir / "checkpoints" / "checkpoint-30"


def test_newest_unfinished_run_wins(tmp_path):
    make_run(tmp_path, "20261024_smoke_abc123", checkpoints=[30])
    make_run(tmp_path, "20261025_smoke_abc123-2", checkpoints=[5])
    make_run(tmp_path, "20261025_smoke_abc123-10", checkpoints=[15])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == tmp_path / "20261025_smoke_abc123-10"


def test_runs_of_other_settings_or_experiments_are_not_continued(tmp_path):
    make_run(tmp_path, "20261025_smoke_ffffff", checkpoints=[10])
    make_run(tmp_path, "20261025_smokey_abc123", checkpoints=[10])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY)
    assert choice.run_dir == tmp_path / "20261025_smoke_abc123"
    assert choice.resume_from is None


def test_resume_off_always_starts_a_new_run(tmp_path):
    make_run(tmp_path, "20261025_smoke_abc123", checkpoints=[10])
    choice = runs.choose_run(tmp_path, "smoke", "abc123", today=TODAY, resume=False)
    assert choice.run_dir == tmp_path / "20261025_smoke_abc123-2"
    assert choice.resume_from is None


def test_an_eval_run_with_outputs_is_continued_when_the_caller_says_what_progress_means(tmp_path):
    run = tmp_path / "20261030_e1_abc123"
    run.mkdir()
    (run / "outputs.jsonl").write_text("{}\n")
    choice = runs.choose_run(
        tmp_path, "e1", "abc123", today="20261031",
        in_progress=lambda d: (d / "outputs.jsonl").is_file(),
        finished=lambda d: (d / "generation_done.json").is_file(),
    )
    assert (choice.run_dir, choice.resume_from, choice.skipped) == (run, None, [])


def test_a_finished_eval_run_is_never_continued(tmp_path):
    run = tmp_path / "20261030_e1_abc123"
    run.mkdir()
    (run / "outputs.jsonl").write_text("{}\n")
    (run / "generation_done.json").write_text("{}")
    choice = runs.choose_run(
        tmp_path, "e1", "abc123", today="20261031",
        in_progress=lambda d: True,
        finished=lambda d: (d / "generation_done.json").is_file(),
    )
    assert choice.run_dir == tmp_path / "20261031_e1_abc123"


# --- the files that describe a run ------------------------------------------------------------------


def test_metrics_json_marks_the_run_finished_with_rounded_numbers(tmp_path):
    run_dir = make_run(tmp_path, "20261025_smoke_abc123", checkpoints=[10])
    assert not runs.is_finished(run_dir)
    runs.write_metrics(run_dir, {"kind": "training", "metrics": {"val_loss": {"value": 1.23456789}}})
    assert runs.is_finished(run_dir)
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved == {"kind": "training", "metrics": {"val_loss": {"value": 1.2346}}}
    assert sorted(p.name for p in run_dir.iterdir()) == ["checkpoints", "metrics.json"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_metrics_json_writes_non_finite_numbers_as_text(tmp_path, bad):
    runs.write_metrics(tmp_path, {"metrics": {"val_loss": {"value": bad}}})
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["val_loss"]["value"] == str(bad)


def test_env_txt_keeps_the_first_start_and_adds_a_line_per_resume(tmp_path):
    runs.write_env(tmp_path, {"gpu_name": "NVIDIA GeForce RTX 3090", "torch": "2.14.1"})
    runs.add_resume_note(tmp_path, "step 10 on node voodoo, NVIDIA A40, job 336400")
    runs.add_resume_note(tmp_path, "step 20 on node voodoo, NVIDIA A40, job 336401")
    lines = (tmp_path / "env.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [
        "gpu_name: NVIDIA GeForce RTX 3090",
        "torch: 2.14.1",
        "resume_1: step 10 on node voodoo, NVIDIA A40, job 336400",
        "resume_2: step 20 on node voodoo, NVIDIA A40, job 336401",
    ]


def test_environment_info_names_the_library_versions():
    info = runs.environment_info()
    for key in ("python", "torch", "transformers", "peft", "trl", "accelerate", "datasets", "node", "git_commit"):
        assert info[key], key


# --- reading env.txt back ---------------------------------------------------------------------------
def test_env_txt_reads_back_as_it_was_written(tmp_path):
    runs.write_env(tmp_path, {"base_model": "Qwen/Qwen3-1.7B", "started": "2026-11-01T09:14:55+00:00"})
    runs.add_resume_note(tmp_path, "aloha: RTX 3090")
    assert runs.read_env(tmp_path) == {"base_model": "Qwen/Qwen3-1.7B", "started": "2026-11-01T09:14:55+00:00",
                                       "resume_1": "aloha: RTX 3090"}


# --- which version of the base model a run used ----------------------------------------------------
QWEN3_COMMIT = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def test_model_revision_is_the_commit_the_cache_holds(cache_model):
    cache_model("Qwen/Qwen3-1.7B", QWEN3_COMMIT)
    assert runs.model_revision("Qwen/Qwen3-1.7B") == QWEN3_COMMIT
    assert runs.model_revision("Qwen/Qwen3-1.7B", revision=QWEN3_COMMIT) == QWEN3_COMMIT


def test_model_revision_is_unknown_for_a_local_folder_or_a_model_not_in_the_cache(cache_model, tmp_path):
    assert runs.model_revision(str(tmp_path)) == "unknown"
    assert runs.model_revision("Qwen/Qwen3-1.7B") == "unknown"


def test_model_revision_of_reviewed_code_is_the_commit_a_job_loads_not_the_newest(cache_model, monkeypatch):
    reviewed, newer = "a" * 40, "b" * 40
    monkeypatch.setitem(runs.REVIEWED_CODE, "org/model", reviewed)
    cache_model("org/model", reviewed, revision="pinned")
    cache_model("org/model", newer)  # main has moved on since the review
    assert runs.model_revision("org/model") == reviewed


# --- which models may run their own Python as they load ---------------------------------------------


def test_a_model_off_the_reviewed_list_never_runs_its_own_code():
    assert runs.load_settings("Qwen/Qwen3-1.7B") == {"revision": None}
    assert runs.load_settings("Qwen/Qwen3-1.7B", "some-commit") == {"revision": "some-commit"}


def test_a_listed_model_loads_only_at_the_commit_that_was_reviewed(monkeypatch):
    monkeypatch.setitem(runs.REVIEWED_CODE, "org/model", "a" * 40)
    trusted = {"revision": "a" * 40, "trust_remote_code": True}
    assert runs.load_settings("org/model") == trusted
    assert runs.load_settings("org/model", "a" * 40) == trusted


def test_a_listed_model_at_any_other_commit_is_not_trusted(monkeypatch):
    monkeypatch.setitem(runs.REVIEWED_CODE, "org/model", "a" * 40)
    assert runs.load_settings("org/model", "b" * 40) == {"revision": "b" * 40}


def test_the_reviewed_list_names_full_commits_never_a_branch():
    """A branch name would let new code in with the next download, which is what the list is there to stop."""
    assert "LiquidAI/LFM3-1.7B" in runs.REVIEWED_CODE
    assert all(re.fullmatch("[0-9a-f]{40}", commit) for commit in runs.REVIEWED_CODE.values())
