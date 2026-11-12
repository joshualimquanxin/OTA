"""scripts/make_submission.py: what goes into each part of the submission and what never does.

Everything here is tiny and made in ``tmp_path``: a git repo with one commit, a stand-in handover folder, a
working folder with the laptop-only files, and an adapters folder.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_submission.py"
spec = importlib.util.spec_from_file_location("make_submission", SCRIPT)
make_submission = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = make_submission  # the script's dataclasses look their module up by name
spec.loader.exec_module(make_submission)

INDEX = "data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2"
ROUTER = "models/router/20261104_router_4089ec"
ADAPTER = "models/adapters/20261030_e1-sft_184c1a"
REDTEAM = ("results/runs/20261110_dev_0f0df8", "results/runs/20261111_dev_696f4b")
ZIP, LARGE = "OTA_submission.zip", "OTA_large_files"


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # bytes, so Windows adds no carriage returns
    return path


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo with committed files and a committed PDF. It is also the working folder (``--local``): it holds an
    .env, a private folder, the training conversations and the red-team run folders, none of them committed."""
    repo = tmp_path / "repo"
    write(repo / "README.md", "# OTA\n")
    write(repo / ".env.example", "GROQ_API_KEY=\n")
    write(repo / ".gitignore", ".env\nprivate/\ndata/sft_*.jsonl\nresults/runs/*\n!results/runs/.gitkeep\n")
    write(repo / ".gitattributes", "* text=auto eol=lf\n")  # as in the real repo: the export keeps LF on Windows too
    write(repo / "src/ota/app/ui.py", "print('hi')\n")
    write(repo / "results/runs/.gitkeep", "")
    write(repo / "docs/slides.pdf", "%PDF")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "first")
    write(repo / ".env", "GROQ_API_KEY=secret\n")
    write(repo / "private/notes.md", "private")
    write(repo / "not_committed.py", "x = 1\n")
    write(repo / "data/sft_v2_train.jsonl", '{"messages": []}\n' * 50)
    write(repo / "data/sft_v2_val.jsonl", '{"messages": []}\n' * 5)
    write(repo / "data/sft_v1_train.jsonl", "the old data, not on the list")
    for run in REDTEAM:
        write(repo / run / "metrics.json", '{"n": 20}')
        write(repo / run / "outputs.jsonl", "{}\n")
    write(repo / REDTEAM[0] / "source.pdf", "%PDF")
    write(repo / REDTEAM[1] / ".env", "GROQ_API_KEY=secret\n")
    write(repo / "results/runs/20261112_dev_other/metrics.json", "a run that is not on the list")
    return repo


@pytest.fixture
def handover(tmp_path: Path) -> Path:
    """The Drive layout in small: a handover folder, with the pieces next to it in sources/processed."""
    handover = tmp_path / "drive" / "handover"
    write(handover / "models/ota-qwen35-q8_0.gguf", "GGUF")
    write(handover / f"{ROUTER}/model.safetensors", "weights " * 1000)  # stored, so its 8,000 bytes all count
    write(handover / f"{ROUTER}/router.json", "{}")
    write(handover / f"{INDEX}.json", "{}")
    write(handover / f"{INDEX}.npz", "vectors")
    write(handover / "README.txt", "not part of the bundle")
    write(handover / "models/ota-q4_k_m.gguf", "another model, not on the list")
    write(handover / ".env", "GROQ_API_KEY=secret\n")
    write(handover / f"{ROUTER}/paper.pdf", "%PDF")
    write(handover / f"{ROUTER}/desktop.ini", "[.ShellClassInfo]")
    write(tmp_path / "drive/sources/processed/chunks_400.jsonl", '{"chunk_id": "a"}\n')
    write(tmp_path / "drive/sources/ifrc2025.pdf", "%PDF")
    with zipfile.ZipFile(handover / "results_runs_7Nov.zip", "w") as runs:
        runs.writestr("results/runs/.gitkeep", "")
        runs.writestr("results/runs/20261103_e1_f0ad1a/metrics.json", '{"n": 117}')
    with zipfile.ZipFile(handover / "results_runs_router_v2_7Nov.zip", "w") as runs:
        runs.writestr("results/runs/20261107_router_aec430/metrics.json", "{}")
    return handover


@pytest.fixture
def adapters(tmp_path: Path) -> Path:
    adapters = tmp_path / "backups" / "adapters"
    write(adapters / "20261030_e1-sft_184c1a/adapter_model.safetensors", "lora")
    write(adapters / "20261030_e1-sft_184c1a/adapter_config.json", "{}")
    write(adapters / "20261101_e1-sft_ea67f0/adapter_model.safetensors", "another adapter, not on the list")
    return adapters


@pytest.fixture
def args(repo, handover, adapters) -> list[str]:
    return ["--repo", str(repo), "--handover", str(handover), "--adapters", str(adapters)]


def plan_for(repo, handover, adapters):
    return make_submission.make_plan("HEAD", repo, handover, repo, adapters)


SMALL = {
    ".env.example", ".gitignore", ".gitattributes", "README.md", "src/ota/app/ui.py", "results/runs/.gitkeep",
    f"{INDEX}.json", f"{INDEX}.npz", "data/processed/chunks_400.jsonl",
    "data/sft_v2_train.jsonl", "data/sft_v2_val.jsonl",
    *(f"{run}/{name}" for run in REDTEAM for name in ("metrics.json", "outputs.jsonl")),
}
ROUTER_FILES = {f"{ROUTER}/model.safetensors", f"{ROUTER}/router.json"}
LARGE_FILES = {"ota-qwen35-q8_0.gguf", "results_runs_7Nov.zip", "results_runs_router_v2_7Nov.zip",
               "adapter_20261030_e1-sft_184c1a.zip"}


@pytest.mark.parametrize("path", [
    ".env", "src/.env", ".env.local", "results/runs/x/.env",
    "ifrc2025.pdf", "data/processed/WHO.PDF", "data/raw/ifrc/notes.txt",
    ".git/config", ".information/plan.md", "secrets/key.txt",
    "models/router/20261104_router_4089ec/desktop.ini", "docs/Thumbs.db", ".DS_Store",
    "../outside.txt", "results/runs/../../outside.txt", "/etc/passwd", "C:/Users/x.txt", "a\\b.txt", "",
])
def test_these_paths_never_go_in(path):
    assert make_submission.left_out_reason(path) is not None


@pytest.mark.parametrize("path", [
    ".env.example", ".gitignore", ".gitattributes", "README.md", "data/eval/core_qa.jsonl",
    "data/processed/chunks_400.jsonl", "models/ota-qwen35-q8_0.gguf", "results/runs/.gitkeep",
    "docs/how_ota_works.png", "src/ota/app/ui.py", "data/sft_v2_train.jsonl",
])
def test_these_paths_may_go_in(path):
    assert make_submission.left_out_reason(path) is None


def test_the_zip_is_the_committed_files_plus_the_listed_small_files_and_the_classifier(repo, handover, adapters):
    plan = plan_for(repo, handover, adapters)
    assert plan.missing == []
    assert plan.router_in_zip
    names = [entry.dest for entry in plan.zip_entries]
    assert set(names) == SMALL | ROUTER_FILES
    assert len(names) == len(set(names))
    assert 0 < plan.zip_size <= make_submission.ZIP_LIMIT


def test_the_large_part_is_the_model_the_run_zips_and_the_adapter(repo, handover, adapters):
    plan = plan_for(repo, handover, adapters)
    assert {item.name for item in plan.large} == LARGE_FILES
    by_name = {item.name: item for item in plan.large}
    assert by_name["ota-qwen35-q8_0.gguf"].path == handover / "models/ota-qwen35-q8_0.gguf"
    assert by_name["results_runs_7Nov.zip"].path == handover / "results_runs_7Nov.zip"  # as it is, not unpacked
    assert {entry.dest for entry in by_name["adapter_20261030_e1-sft_184c1a.zip"].entries} == {
        f"{ADAPTER}/adapter_model.safetensors", f"{ADAPTER}/adapter_config.json"}
    assert not any(entry.dest.startswith("results/runs/20261103") for entry in plan.zip_entries)


def test_nothing_uncommitted_and_no_env_or_pdf_is_in_either_part(repo, handover, adapters):
    plan = plan_for(repo, handover, adapters)
    names = [entry.dest for entry in plan.zip_entries] + [e.dest for item in plan.large for e in item.entries]
    assert not any(name.lower().endswith(".pdf") or name.split("/")[-1] == ".env" for name in names)
    assert not any(name.startswith(("private/", "not_committed")) or ".." in name for name in names)
    assert not any("sft_v1" in name or "20261112_dev_other" in name or "ea67f0" in name for name in names)
    left_out = " ".join(what for what, _ in plan.left_out)
    for dropped in ("docs/slides.pdf", f"{ROUTER}/paper.pdf", f"{ROUTER}/desktop.ini", f"{REDTEAM[0]}/source.pdf",
                    f"{REDTEAM[1]}/.env"):
        assert dropped in left_out


def test_each_small_file_comes_from_its_own_source(repo, handover, adapters):
    by_dest = {entry.dest: entry for entry in plan_for(repo, handover, adapters).zip_entries}
    pieces = by_dest["data/processed/chunks_400.jsonl"].path.resolve()
    assert pieces == (handover.parent / "sources/processed/chunks_400.jsonl").resolve()
    assert by_dest["data/sft_v2_train.jsonl"].path == repo / "data/sft_v2_train.jsonl"
    assert by_dest[f"{REDTEAM[1]}/metrics.json"].path == repo / REDTEAM[1] / "metrics.json"
    assert by_dest["results/runs/.gitkeep"].origin == "git"


def test_a_classifier_that_does_not_fit_goes_to_the_large_part_as_a_zip(repo, handover, adapters, monkeypatch):
    without = make_submission.packed_size(plan_for(repo, handover, adapters).entries)
    monkeypatch.setattr(make_submission, "ZIP_LIMIT", without + 1000)  # the classifier's weights are 8,000 bytes
    plan = plan_for(repo, handover, adapters)
    assert not plan.router_in_zip
    assert {entry.dest for entry in plan.zip_entries} == SMALL
    assert plan.zip_size == without
    router = next(item for item in plan.large if item.name == "router_20261104_router_4089ec.zip")
    assert {entry.dest for entry in router.entries} == ROUTER_FILES


def test_a_zip_over_the_limit_even_without_the_classifier_stops_the_build(args, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make_submission, "ZIP_LIMIT", 500)
    out = tmp_path / "out"
    assert make_submission.main([*args, "--out", str(out)]) == 1
    assert make_submission.main([*args, "--dry-run"]) == 1
    assert not out.exists()
    assert "STOP" in capsys.readouterr().err


def test_a_dry_run_lists_both_parts_and_writes_nothing(args, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = sorted(path.name for path in tmp_path.iterdir())
    assert make_submission.main([*args, "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    for name in SMALL | ROUTER_FILES | LARGE_FILES:
        assert name in printed
    assert f"Part 1: {len(SMALL | ROUTER_FILES)} files" in printed and "Part 2: 4 files" in printed
    assert "Dry run: nothing written." in printed


def test_the_build_writes_the_zip_and_the_large_files_folder(args, handover, tmp_path):
    out = tmp_path / "out"
    assert make_submission.main([*args, "--out", str(out)]) == 0
    assert sorted(path.name for path in out.iterdir()) == [LARGE, ZIP]
    with zipfile.ZipFile(out / ZIP) as bundle:
        in_zip = {name: bundle.read(name) for name in bundle.namelist()}
    assert set(in_zip) == {f"OTA/{name}" for name in SMALL | ROUTER_FILES}
    assert in_zip["OTA/README.md"] == b"# OTA\n"
    assert in_zip["OTA/data/processed/chunks_400.jsonl"] == b'{"chunk_id": "a"}\n'
    assert in_zip[f"OTA/{REDTEAM[0]}/metrics.json"] == b'{"n": 20}'
    assert (out / ZIP).stat().st_size <= make_submission.ZIP_LIMIT

    assert {path.name for path in (out / LARGE).iterdir()} == LARGE_FILES | {"README.txt"}
    assert (out / LARGE / "ota-qwen35-q8_0.gguf").read_bytes() == b"GGUF"
    assert (out / LARGE / "results_runs_7Nov.zip").read_bytes() == (handover / "results_runs_7Nov.zip").read_bytes()
    with zipfile.ZipFile(out / LARGE / "adapter_20261030_e1-sft_184c1a.zip") as adapter:
        assert adapter.read(f"{ADAPTER}/adapter_model.safetensors") == b"lora"


def test_the_large_files_readme_names_every_file_and_where_it_goes(args, tmp_path):
    out = tmp_path / "out"
    assert make_submission.main([*args, "--out", str(out)]) == 0
    readme = (out / LARGE / "README.txt").read_text(encoding="utf-8")
    for name in LARGE_FILES:
        assert name in readme
    for place in ("OTA/models/", "OTA/results/runs/", f"OTA/{ADAPTER}/", ZIP, "docs/SETUP.md",
                  make_submission.SHARED_FOLDER):
        assert place in readme


@pytest.mark.parametrize("gone", ["handover:models/ota-qwen35-q8_0.gguf", "handover:results_runs_7Nov.zip",
                                  "repo:data/sft_v2_val.jsonl", "adapters:20261030_e1-sft_184c1a/adapter_config.json"])
def test_a_missing_file_stops_the_build(gone, repo, handover, adapters, args, tmp_path, capsys):
    root, name = gone.split(":")
    target = {"handover": handover, "repo": repo, "adapters": adapters}[root] / name
    target.unlink()
    if root == "adapters":
        (target.parent / "adapter_model.safetensors").unlink()  # an adapter folder with no files left
    out = tmp_path / "out"
    assert make_submission.main([*args, "--out", str(out)]) == 1
    assert not out.exists()
    assert "MISSING" in capsys.readouterr().out


def test_a_run_zip_holding_a_pdf_or_a_stray_file_stops_the_build(args, handover, tmp_path, capsys):
    with zipfile.ZipFile(handover / "results_runs_7Nov.zip", "a") as runs:
        runs.writestr("results/runs/20261103_e1_f0ad1a/source.pdf", "%PDF")
        runs.writestr("elsewhere/notes.txt", "not a run folder")
    out = tmp_path / "out"
    assert make_submission.main([*args, "--out", str(out)]) == 1
    assert not out.exists()
    printed = capsys.readouterr().out
    assert "source.pdf" in printed and "elsewhere/notes.txt" in printed


def test_existing_output_is_not_overwritten(args, tmp_path):
    out = tmp_path / "out"
    kept = write(out / ZIP, "keep me")
    assert make_submission.main([*args, "--out", str(out)]) == 1
    assert kept.read_text(encoding="utf-8") == "keep me"
    assert not (out / LARGE).exists()


def test_out_is_required_unless_it_is_a_dry_run(args):
    with pytest.raises(SystemExit):
        make_submission.main(args)
