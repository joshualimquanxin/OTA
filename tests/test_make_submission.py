"""scripts/make_submission.py: what goes into the submission bundle and what never does.

Everything here is tiny and made in ``tmp_path``: a git repo with one commit and a stand-in handover folder.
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


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo with committed files, a committed PDF, and an .env and an ignored file that were never committed."""
    repo = tmp_path / "repo"
    write(repo / "README.md", "# OTA\n")
    write(repo / ".env.example", "GROQ_API_KEY=\n")
    write(repo / ".gitignore", ".env\nprivate/\n")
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
    return repo


@pytest.fixture
def handover(tmp_path: Path) -> Path:
    """The Drive layout in small: a handover folder, with the pieces next to it in sources/processed."""
    handover = tmp_path / "drive" / "handover"
    write(handover / "models/ota-qwen35-q8_0.gguf", "GGUF")
    write(handover / f"{ROUTER}/model.safetensors", "weights")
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
        runs.writestr("results/runs/20261103_e1_f0ad1a/source.pdf", "%PDF")
        runs.writestr("results/runs/../../outside.txt", "escape")
        runs.writestr("elsewhere/notes.txt", "not a run folder")
        runs.writestr("results/runs/20261103_e1_f0ad1a/.env", "GROQ_API_KEY=secret\n")
    with zipfile.ZipFile(handover / "results_runs_router_v2_7Nov.zip", "w") as runs:
        runs.writestr("results/runs/20261107_router_aec430/metrics.json", "{}")
    return handover


EXPECTED = {
    ".env.example", ".gitignore", ".gitattributes", "README.md", "src/ota/app/ui.py", "results/runs/.gitkeep",
    "models/ota-qwen35-q8_0.gguf", f"{ROUTER}/model.safetensors", f"{ROUTER}/router.json",
    f"{INDEX}.json", f"{INDEX}.npz", "data/processed/chunks_400.jsonl",
    "results/runs/20261103_e1_f0ad1a/metrics.json", "results/runs/20261107_router_aec430/metrics.json",
}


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
    "docs/how_ota_works.png", "src/ota/app/ui.py",
])
def test_these_paths_may_go_in(path):
    assert make_submission.left_out_reason(path) is None


def test_the_plan_is_the_committed_files_plus_the_listed_handover_files(repo, handover):
    plan = make_submission.make_plan("HEAD", repo, handover)
    assert {entry.dest for entry in plan.entries} == EXPECTED
    assert plan.missing == []
    assert len(plan.entries) == len(EXPECTED)  # nothing twice: the zip's .gitkeep gives way to git's


def test_nothing_uncommitted_and_no_env_or_pdf_is_in_the_plan(repo, handover):
    plan = make_submission.make_plan("HEAD", repo, handover)
    names = [entry.dest for entry in plan.entries]
    assert not any(name.endswith(".pdf") or name.split("/")[-1] == ".env" for name in names)
    assert not any(name.startswith(("private/", "not_committed")) or ".." in name for name in names)
    left_out = " ".join(what for what, _ in plan.left_out)
    for dropped in ("docs/slides.pdf", f"{ROUTER}/paper.pdf", f"{ROUTER}/desktop.ini", "20261103_e1_f0ad1a/source.pdf", "elsewhere/notes.txt",
                    "outside.txt", "20261103_e1_f0ad1a/.env"):
        assert dropped in left_out


def test_each_handover_file_lands_in_its_repo_place(repo, handover):
    plan = make_submission.make_plan("HEAD", repo, handover)
    by_dest = {entry.dest: entry for entry in plan.entries}
    pieces = by_dest["data/processed/chunks_400.jsonl"].path.resolve()
    assert pieces == (handover.parent / "sources/processed/chunks_400.jsonl").resolve()
    assert by_dest["results/runs/20261103_e1_f0ad1a/metrics.json"].member == "results/runs/20261103_e1_f0ad1a/metrics.json"
    assert by_dest["results/runs/.gitkeep"].origin == "git"
    assert by_dest["models/ota-qwen35-q8_0.gguf"].size == 4


def test_a_dry_run_lists_everything_and_writes_nothing(repo, handover, tmp_path, capsys):
    out = tmp_path / "bundle.zip"
    code = make_submission.main(["--repo", str(repo), "--handover", str(handover), "--out", str(out), "--dry-run"])
    printed = capsys.readouterr().out
    assert code == 0 and not out.exists()
    for name in EXPECTED:
        assert name in printed
    assert f"{len(EXPECTED)} files" in printed and "Dry run: nothing written." in printed


def test_the_zip_and_the_folder_hold_the_same_files(repo, handover, tmp_path):
    as_zip, as_folder = tmp_path / "bundle.zip", tmp_path / "bundle"
    assert make_submission.main(["--repo", str(repo), "--handover", str(handover), "--out", str(as_zip)]) == 0
    assert make_submission.main(["--repo", str(repo), "--handover", str(handover), "--out", str(as_folder)]) == 0
    with zipfile.ZipFile(as_zip) as bundle:
        in_zip = {name: bundle.read(name) for name in bundle.namelist()}
    assert set(in_zip) == {f"OTA/{name}" for name in EXPECTED}
    in_folder = {path.relative_to(as_folder).as_posix() for path in as_folder.rglob("*") if path.is_file()}
    assert in_folder == EXPECTED
    assert in_zip["OTA/models/ota-qwen35-q8_0.gguf"] == b"GGUF"
    assert in_zip["OTA/results/runs/20261103_e1_f0ad1a/metrics.json"] == b'{"n": 117}'
    assert (as_folder / "README.md").read_bytes() == b"# OTA\n"
    assert (as_folder / "data/processed/chunks_400.jsonl").read_text(encoding="utf-8") == '{"chunk_id": "a"}\n'


def test_a_missing_handover_file_stops_the_build(repo, handover, tmp_path, capsys):
    (handover / "models/ota-qwen35-q8_0.gguf").unlink()
    out = tmp_path / "bundle.zip"
    assert make_submission.main(["--repo", str(repo), "--handover", str(handover), "--out", str(out)]) == 1
    assert not out.exists()
    assert "MISSING" in capsys.readouterr().out


def test_an_existing_output_is_not_overwritten(repo, handover, tmp_path):
    out = write(tmp_path / "bundle.zip", "keep me")
    assert make_submission.main(["--repo", str(repo), "--handover", str(handover), "--out", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "keep me"
