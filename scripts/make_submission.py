"""Build the submission bundle: a clean export of the code plus the big files git never holds.

    python scripts/make_submission.py --dry-run                  # list every file and the total, write nothing
    python scripts/make_submission.py --out OTA_submission.zip   # a zip with one folder, OTA/, inside
    python scripts/make_submission.py --out some/folder          # the same files as a plain folder

Two parts go in, and nothing else can (project log row 190):

1. ``git archive`` of ``--ref`` (default HEAD). Only committed files are exported, so ``.env``, ``.git``, anything
   git-ignored and anything private to one laptop can't get in.
2. A fixed list of files from the handover folder (``--handover``), each copied to its place in the repo layout:
   the shipped GGUF, the triage classifier's folder, the saved search index, the 400-token pieces, and the run
   folders, which are unpacked from their zips into ``results/runs/``.

``left_out_reason`` is a second lock on top of that: a ``.env`` file, a PDF or anything under ``data/raw/`` is
dropped wherever it comes from, and listed under "Left out". The source PDFs are not ours to hand on
(data/DATA_CARD.md), so the bundle never carries them.

Standard library only, so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parent.parent
HANDOVER = Path(r"G:\My Drive\IS469 G2T1 OTA\handover")
TOP_FOLDER = "OTA"  # the one folder inside the zip; the phone commands expect ~/OTA

# Where each file goes in the bundle, and where to look for it under the handover folder (first one found).
HEAVY_FILES: dict[str, tuple[str, ...]] = {
    "models/ota-qwen35-q8_0.gguf": ("models/ota-qwen35-q8_0.gguf",),
    "data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.json":
        ("data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.json",),
    "data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.npz":
        ("data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.npz",),
    # The pieces are shared in the Drive folder's sources/processed, next to the handover folder.
    "data/processed/chunks_400.jsonl": ("data/processed/chunks_400.jsonl", "../sources/processed/chunks_400.jsonl"),
}
HEAVY_FOLDERS = ("models/router/20261104_router_4089ec",)
RUN_ZIPS = ("results_runs_7Nov.zip", "results_runs_router_v2_7Nov.zip")
RUNS_PREFIX = "results/runs/"

ALREADY_PACKED = {".gguf", ".safetensors", ".npz", ".png", ".zip"}  # stored as they are: deflating them gains nothing


@dataclass
class Entry:
    dest: str                    # the path inside the bundle, with forward slashes
    size: int
    origin: str                  # "git", or the handover file or zip it comes from
    data: bytes | None = None    # a git file's content
    path: Path | None = None     # a file on disk
    member: str | None = None    # a member of the zip at ``path``


@dataclass
class Plan:
    entries: list[Entry] = field(default_factory=list)
    left_out: list[tuple[str, str]] = field(default_factory=list)  # (what, why)
    missing: list[str] = field(default_factory=list)

    def add(self, entry: Entry) -> None:
        reason = left_out_reason(entry.dest)
        if reason is None and any(entry.dest == other.dest for other in self.entries):
            reason = "already in the bundle"
        if reason is None:
            self.entries.append(entry)
        else:
            self.left_out.append((f"{entry.dest} (from {entry.origin})", reason))

    @property
    def total(self) -> int:
        return sum(entry.size for entry in self.entries)


def left_out_reason(dest: str) -> str | None:
    """Why a path must never be in the bundle, or None when it may go in."""
    parts = PurePosixPath(dest).parts
    name = parts[-1] if parts else ""
    if not parts or dest.startswith("/") or ".." in parts or ":" in dest or "\\" in dest:
        return "not a plain path inside the bundle"
    if (name == ".env" or name.startswith(".env.")) and name != ".env.example":
        return "an .env file holds API keys"
    if name.lower().endswith(".pdf"):
        return "a PDF: the sources are not ours to hand on"
    if parts[:2] == ("data", "raw"):
        return "data/raw/ holds the downloaded sources"
    if ".git" in parts or ".information" in parts or "secrets" in parts:
        return "private to the working folder"
    if name.lower() in ("desktop.ini", "thumbs.db", ".ds_store"):
        return "a file the operating system or Drive adds to a folder"
    return None


def git_entries(ref: str, repo: Path) -> list[Entry]:
    """Every file ``git archive`` exports for ``ref``: committed files only."""
    done = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", ref], capture_output=True)
    if done.returncode != 0:
        raise SystemExit(f"git archive {ref} failed: {done.stderr.decode(errors='replace').strip()}")
    entries = []
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as archive:
        for item in archive:
            if item.isfile():
                entries.append(Entry(item.name, item.size, "git", data=archive.extractfile(item).read()))
    return entries


def heavy_entries(handover: Path, plan: Plan) -> None:
    """Add the handover folder's files to ``plan``, each at its place in the repo layout."""
    for dest, candidates in HEAVY_FILES.items():
        found = next((handover / name for name in candidates if (handover / name).is_file()), None)
        if found is None:
            plan.missing.append(f"{dest} (looked for {' or '.join(candidates)} under {handover})")
        else:
            plan.add(Entry(dest, found.stat().st_size, found.name, path=found))
    for folder in HEAVY_FOLDERS:
        files = sorted(path for path in (handover / folder).rglob("*") if path.is_file())
        if not files:
            plan.missing.append(f"{folder}/ (no files in {handover / folder})")
        for path in files:
            dest = f"{folder}/{path.relative_to(handover / folder).as_posix()}"
            plan.add(Entry(dest, path.stat().st_size, folder, path=path))
    for name in RUN_ZIPS:
        source = handover / name
        if not source.is_file():
            plan.missing.append(f"{name} (not in {handover})")
            continue
        with zipfile.ZipFile(source) as runs:
            for info in runs.infolist():
                if info.is_dir():
                    continue
                if not info.filename.startswith(RUNS_PREFIX):
                    plan.left_out.append((f"{info.filename} (from {name})", f"not under {RUNS_PREFIX}"))
                    continue
                plan.add(Entry(info.filename, info.file_size, name, path=source, member=info.filename))


def make_plan(ref: str, repo: Path, handover: Path) -> Plan:
    plan = Plan()
    for entry in git_entries(ref, repo):
        plan.add(entry)
    heavy_entries(handover, plan)
    return plan


def _open(entry: Entry, zips: dict[Path, zipfile.ZipFile]):
    """A readable stream of an entry's content."""
    if entry.data is not None:
        return io.BytesIO(entry.data)
    if entry.member is None:
        return entry.path.open("rb")
    if entry.path not in zips:
        zips[entry.path] = zipfile.ZipFile(entry.path)
    return zips[entry.path].open(entry.member)


def write_folder(plan: Plan, out: Path) -> None:
    zips: dict[Path, zipfile.ZipFile] = {}
    try:
        for entry in plan.entries:
            target = out / entry.dest
            target.parent.mkdir(parents=True, exist_ok=True)
            with _open(entry, zips) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, 1 << 20)
    finally:
        for opened in zips.values():
            opened.close()


def write_zip(plan: Plan, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    zips: dict[Path, zipfile.ZipFile] = {}
    try:
        with zipfile.ZipFile(out, "w") as bundle:
            for entry in plan.entries:
                packed = PurePosixPath(entry.dest).suffix.lower() in ALREADY_PACKED
                info = zipfile.ZipInfo(f"{TOP_FOLDER}/{entry.dest}")
                info.compress_type = zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                info.file_size = entry.size  # so zipfile itself switches to ZIP64 for a file near 2 GB or more
                with _open(entry, zips) as source, bundle.open(info, "w") as sink:
                    shutil.copyfileobj(source, sink, 1 << 20)
    finally:
        for opened in zips.values():
            opened.close()


def report(plan: Plan) -> None:
    for entry in plan.entries:
        print(f"{entry.size:>14,}  {entry.dest}")
    if plan.left_out:
        print("\nLeft out:")
        for what, why in plan.left_out:
            print(f"  {what}: {why}")
    if plan.missing:
        print("\nMISSING (the bundle is not complete without these):")
        for what in plan.missing:
            print(f"  {what}")
    from_git = [entry for entry in plan.entries if entry.origin == "git"]
    heavy = len(plan.entries) - len(from_git)
    print(f"\n{len(plan.entries)} files, {plan.total:,} bytes ({plan.total / 1e9:.2f} GB): "
          f"{len(from_git)} from git ({sum(entry.size for entry in from_git) / 1e6:.1f} MB), "
          f"{heavy} from the handover folder; {len(plan.left_out)} left out, {len(plan.missing)} missing.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the submission folder or zip: a clean git export plus the "
                                                 "model, the classifier, the index, the pieces and the run folders.")
    parser.add_argument("--ref", default="HEAD", help="the commit, branch or tag to export (default: HEAD)")
    parser.add_argument("--repo", type=Path, default=REPO, help="the repo folder (default: this script's repo)")
    parser.add_argument("--handover", type=Path, default=HANDOVER,
                        help=f"the folder with the big files (default: {HANDOVER})")
    parser.add_argument("--out", type=Path, default=Path("OTA_submission.zip"),
                        help="a .zip file or a folder to write (default: OTA_submission.zip); it must not exist yet")
    parser.add_argument("--dry-run", action="store_true",
                        help="print every file with its size and the total; write nothing")
    args = parser.parse_args(argv)

    plan = make_plan(args.ref, args.repo, args.handover)
    report(plan)
    if plan.missing:
        print("Nothing written: some files are missing.", file=sys.stderr)
        return 1
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0
    if args.out.exists():
        print(f"Nothing written: {args.out} is already there. Delete it or give another --out.", file=sys.stderr)
        return 1
    if args.out.suffix.lower() == ".zip":
        write_zip(plan, args.out)
    else:
        write_folder(plan, args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
