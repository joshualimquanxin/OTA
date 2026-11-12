"""Build the two parts of the submission (project log row 191).

    python scripts/make_submission.py --dry-run          # list every file and both totals, write nothing
    python scripts/make_submission.py --out some/folder  # writes OTA_submission.zip and OTA_large_files/ there

eLearn takes files up to about 146 MB, so the submission is two parts:

1. ``OTA_submission.zip``, for eLearn, with one folder ``OTA/`` inside. It must stay under ``ZIP_LIMIT`` (140 MB);
   the script stops with an error if it doesn't. It holds
   - ``git archive`` of ``--ref`` (default HEAD): committed files only, so ``.env``, ``.git``, anything git-ignored
     and anything private to one laptop can't get in;
   - the small files git never holds, each at its place in the repo layout: the 400-token pieces and the saved
     search index (from ``--handover``), the training conversations and the two red-team run folders (from
     ``--local``, the working folder on the laptop);
   - the triage classifier's folder, if the zip is still under the limit with it.
2. ``OTA_large_files/``, for the shared OneDrive folder: the shipped GGUF, the two zips of run folders as they
   are, the LoRA adapter the GGUF was exported from (zipped, from ``--adapters``), the classifier as a zip if it
   didn't fit in part 1, and a ``README.txt`` that says what each file is and where it goes.

``left_out_reason`` is a second lock on top of that: a ``.env`` file, a PDF or anything under ``data/raw/`` is
dropped wherever it comes from, and listed under "Left out"; a run zip that holds one stops the build. The source
PDFs are not ours to hand on (data/DATA_CARD.md), so neither part ever carries them.

Standard library only, so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parent.parent
HANDOVER = Path(r"G:\My Drive\IS469 G2T1 OTA\handover")
ADAPTERS = Path.home() / "Documents" / "OTA-backups" / "ota" / "models" / "adapters"
SHARED_FOLDER = ("https://smu-my.sharepoint.com/:f:/g/personal/joshua_lim_2024_computing_smu_edu_sg/"
                 "IgCcH7uvdyO1QZrffUgt3DK0AQmDQ64MbX12AJdFTmCaAP8?e=FpHWOZ")

ZIP_NAME = "OTA_submission.zip"
LARGE_NAME = "OTA_large_files"
TOP_FOLDER = "OTA"            # the one folder inside the zip; the phone commands expect ~/OTA
ZIP_LIMIT = 140_000_000       # bytes; eLearn's limit is 146.48 MB a file, so this leaves room however it counts

# Part 1, from the handover folder: where each file goes, and where to look for it (first one found).
HANDOVER_FILES: dict[str, tuple[str, ...]] = {
    "data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.json":
        ("data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.json",),
    "data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.npz":
        ("data/index/chunks_400__sentence-transformers-all-MiniLM-L6-v2.npz",),
    # The pieces are shared in the Drive folder's sources/processed, next to the handover folder.
    "data/processed/chunks_400.jsonl": ("data/processed/chunks_400.jsonl", "../sources/processed/chunks_400.jsonl"),
}
# Part 1, from the working folder on the laptop (--local): the same path there and in the bundle.
LOCAL_FILES = ("data/sft_v2_train.jsonl", "data/sft_v2_val.jsonl")
LOCAL_FOLDERS = ("results/runs/20261110_dev_0f0df8", "results/runs/20261111_dev_696f4b")  # results/redteam_summary.md
# Part 1 if it fits, else part 2 as a zip.
ROUTER = "models/router/20261104_router_4089ec"
# Part 2.
GGUF = "models/ota-qwen35-q8_0.gguf"
RUN_ZIPS = ("results_runs_7Nov.zip", "results_runs_router_v2_7Nov.zip")
RUNS_PREFIX = "results/runs/"
ADAPTER = "20261030_e1-sft_184c1a"  # configs/eval_models.yaml, e1-sft-qwen35-2b; it goes to models/adapters/

ALREADY_PACKED = {".gguf", ".safetensors", ".npz", ".png", ".zip", ".bin"}  # stored: deflating them gains nothing

NOTES = {
    "gguf": ("The model the app runs: Qwen3.5-2B, fine-tuned, as a q8_0 file for Ollama.",
             "Put it in OTA/models/ (next to the Modelfiles)."),
    RUN_ZIPS[0]: ("105 run folders: the saved answers behind E1, E3, E4, E6, E7 and J, and the phone runs.",
                  "Unzip it into the OTA folder itself; it fills OTA/results/runs/."),
    RUN_ZIPS[1]: ("5 run folders: the triage classifier v2 (not shipped) and its four E7 replays.",
                  "Unzip it into the OTA folder itself; it adds to OTA/results/runs/."),
    "adapter": ("The LoRA adapter the GGUF was exported from (run 20261030_e1-sft_184c1a). Only needed to run the "
                "'hf' variants in configs/eval_models.yaml or to export the GGUF again.",
                "Unzip it into the OTA folder itself; it makes OTA/models/adapters/20261030_e1-sft_184c1a/."),
    "router": ("The triage classifier the safety layer uses. It did not fit in OTA_submission.zip.",
               "Unzip it into the OTA folder itself; it makes OTA/models/router/20261104_router_4089ec/."),
}


@dataclass
class Entry:
    dest: str                    # the path inside the bundle, with forward slashes
    size: int
    origin: str                  # "git", or the folder or file it comes from
    data: bytes | None = None    # a git file's content
    path: Path | None = None     # a file on disk


@dataclass
class LargeItem:
    name: str                                            # the file's name in OTA_large_files/
    what: str
    where: str
    path: Path | None = None                             # a file copied as it is
    entries: list[Entry] = field(default_factory=list)   # or the files packed into a new zip

    @property
    def size(self) -> int:
        """Bytes; for a zip made here, its contents' (they are stored, so the zip is slightly larger)."""
        return self.path.stat().st_size if self.path is not None else sum(entry.size for entry in self.entries)


@dataclass
class Plan:
    entries: list[Entry] = field(default_factory=list)   # part 1, the zip
    router: list[Entry] = field(default_factory=list)    # part 1 if it fits, else part 2
    large: list[LargeItem] = field(default_factory=list)  # part 2
    left_out: list[tuple[str, str]] = field(default_factory=list)  # (what, why)
    missing: list[str] = field(default_factory=list)
    router_in_zip: bool = False
    zip_size: int = 0            # the packed size of part 1, set by ``decide``

    def add(self, entry: Entry, to: list[Entry] | None = None) -> None:
        to = self.entries if to is None else to
        reason = left_out_reason(entry.dest)
        if reason is None and any(entry.dest == other.dest for other in to):
            reason = "already in the bundle"
        if reason is None:
            to.append(entry)
        else:
            self.left_out.append((f"{entry.dest} (from {entry.origin})", reason))

    @property
    def zip_entries(self) -> list[Entry]:
        return self.entries + (self.router if self.router_in_zip else [])

    @property
    def large_total(self) -> int:
        return sum(item.size for item in self.large)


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


def folder_entries(folder: Path, dest: str, plan: Plan, to: list[Entry] | None = None) -> None:
    """Add every file under ``folder`` at ``dest/...``; an empty or absent folder is reported as missing."""
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    if not files:
        plan.missing.append(f"{dest}/ (no files in {folder})")
    for path in files:
        plan.add(Entry(f"{dest}/{path.relative_to(folder).as_posix()}", path.stat().st_size, dest, path=path), to)


def small_entries(handover: Path, local: Path, plan: Plan) -> None:
    """Part 1's files that git doesn't hold, and the classifier's folder, which joins them if it fits."""
    for dest, candidates in HANDOVER_FILES.items():
        found = next((handover / name for name in candidates if (handover / name).is_file()), None)
        if found is None:
            plan.missing.append(f"{dest} (looked for {' or '.join(candidates)} under {handover})")
        else:
            plan.add(Entry(dest, found.stat().st_size, "the handover folder", path=found))
    for dest in LOCAL_FILES:
        if (local / dest).is_file():
            plan.add(Entry(dest, (local / dest).stat().st_size, "the working folder", path=local / dest))
        else:
            plan.missing.append(f"{dest} (not in {local}; see --local)")
    for dest in LOCAL_FOLDERS:
        folder_entries(local / dest, dest, plan)
    folder_entries(handover / ROUTER, ROUTER, plan, plan.router)


def large_items(handover: Path, adapters: Path, plan: Plan) -> None:
    """Part 2: the GGUF and the run zips as they are, and the adapter as a zip made here."""
    gguf = handover / GGUF
    if gguf.is_file():
        plan.large.append(LargeItem(gguf.name, *NOTES["gguf"], path=gguf))
    else:
        plan.missing.append(f"{GGUF} (not in {handover})")
    for name in RUN_ZIPS:
        source = handover / name
        if not source.is_file():
            plan.missing.append(f"{name} (not in {handover})")
            continue
        with zipfile.ZipFile(source) as runs:  # it goes as it is, so it must hold nothing that may not go
            bad = [info.filename for info in runs.infolist() if not info.is_dir()
                   and (not info.filename.startswith(RUNS_PREFIX) or left_out_reason(info.filename))]
        if bad:
            plan.missing.append(f"{name} holds files that may not go in ({', '.join(bad[:5])}): make it again without them")
        else:
            plan.large.append(LargeItem(name, *NOTES[name], path=source))
    adapter = LargeItem(f"adapter_{ADAPTER}.zip", *NOTES["adapter"])
    folder_entries(adapters / ADAPTER, f"models/adapters/{ADAPTER}", plan, adapter.entries)
    if adapter.entries:
        plan.large.append(adapter)


class _Counter:
    """A sink that only counts, so a zip's size can be measured without writing it."""

    def __init__(self) -> None:
        self.size = 0

    def write(self, data: bytes) -> int:
        self.size += len(data)
        return len(data)

    def flush(self) -> None:
        pass


def write_zip(entries: list[Entry], sink, top: str = "") -> None:
    """Pack ``entries`` into the file or sink, under the folder ``top`` if given."""
    stamp = time.localtime()[:6]  # without it every unpacked file is dated 1980
    with zipfile.ZipFile(sink, "w") as bundle:
        for entry in entries:
            packed = PurePosixPath(entry.dest).suffix.lower() in ALREADY_PACKED
            info = zipfile.ZipInfo(f"{top}/{entry.dest}" if top else entry.dest, date_time=stamp)
            info.compress_type = zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.file_size = entry.size
            with bundle.open(info, "w") as target:
                if entry.data is not None:
                    target.write(entry.data)
                else:
                    with entry.path.open("rb") as source:
                        shutil.copyfileobj(source, target, 1 << 20)


def packed_size(entries: list[Entry]) -> int:
    counter = _Counter()
    write_zip(entries, counter, TOP_FOLDER)
    return counter.size


def decide(plan: Plan) -> None:
    """Measure part 1 and put the classifier in it if it stays under the limit; otherwise the classifier goes to
    part 2 as a zip. ``plan.zip_size`` is the packed size either way."""
    plan.router_in_zip = bool(plan.router)
    plan.zip_size = packed_size(plan.zip_entries)
    if plan.router and plan.zip_size > ZIP_LIMIT:
        plan.router_in_zip = False
        plan.zip_size = packed_size(plan.zip_entries)
        plan.large.append(LargeItem(f"router_{PurePosixPath(ROUTER).name}.zip", *NOTES["router"], entries=plan.router))


def make_plan(ref: str, repo: Path, handover: Path, local: Path, adapters: Path) -> Plan:
    plan = Plan()
    for entry in git_entries(ref, repo):
        plan.add(entry)
    small_entries(handover, local, plan)
    large_items(handover, adapters, plan)
    if not plan.missing:
        decide(plan)
    return plan


def readme_text(plan: Plan) -> str:
    lines = ["OTA large files (IS469 G2T1, Offline Trail Assistant)", "",
             f"These files are too big for eLearn. They go with {ZIP_NAME}, which is on eLearn.",
             f"This folder online: {SHARED_FOLDER}", "",
             f"First unzip {ZIP_NAME}; it makes one folder, {TOP_FOLDER}. Then, for each file here:", ""]
    for item in plan.large:
        lines += [f"{item.name}  ({item.size / 1e6:,.0f} MB)", f"  {item.what}", f"  {item.where}", ""]
    lines += ["To run the app you need only the .gguf file. The run folders are for re-scoring the saved answers.",
              f"Step by step: docs/SETUP.md inside {ZIP_NAME}. What each level of reproduction needs: README.md, "
              "\"Reproduce\".", ""]
    return "\n".join(lines)


def write_large(plan: Plan, folder: Path) -> None:
    folder.mkdir(parents=True)
    for item in plan.large:
        if item.path is not None:
            shutil.copyfile(item.path, folder / item.name)
        else:
            with (folder / item.name).open("wb") as sink:
                write_zip(item.entries, sink)
    (folder / "README.txt").write_text(readme_text(plan), encoding="utf-8")


def report(plan: Plan) -> None:
    print(f"Part 1: {ZIP_NAME} (for eLearn), one folder {TOP_FOLDER}/ inside")
    for entry in plan.zip_entries:
        print(f"{entry.size:>14,}  {entry.dest}")
    print(f"\nPart 2: {LARGE_NAME}/ (for the shared OneDrive folder)")
    for item in plan.large:
        print(f"{item.size:>14,}  {item.name}")
        for entry in item.entries:
            print(f"{entry.size:>14,}      {entry.dest}")
    print(f"{'':>14}  README.txt (written by this script)")
    if plan.left_out:
        print("\nLeft out:")
        for what, why in plan.left_out:
            print(f"  {what}: {why}")
    if plan.missing:
        print("\nMISSING or not usable (nothing can be built without these):")
        for what in plan.missing:
            print(f"  {what}")
        return
    files = plan.zip_entries
    from_git = [entry for entry in files if entry.origin == "git"]
    print(f"\nPart 1: {len(files)} files ({len(from_git)} from git), {sum(entry.size for entry in files):,} bytes "
          f"unpacked; the zip is {plan.zip_size:,} bytes ({plan.zip_size / 1e6:.1f} MB), limit {ZIP_LIMIT:,}. "
          f"The classifier is in {'the zip' if plan.router_in_zip else 'part 2: it did not fit'}.")
    print(f"Part 2: {len(plan.large)} files and README.txt, {plan.large_total:,} bytes ({plan.large_total / 1e9:.2f} GB).")
    print(f"{len(plan.left_out)} left out.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Build {ZIP_NAME} (for eLearn, under 140 MB) and {LARGE_NAME}/ "
                                                 "(for the shared OneDrive folder).")
    parser.add_argument("--ref", default="HEAD", help="the commit, branch or tag to export (default: HEAD)")
    parser.add_argument("--repo", type=Path, default=REPO, help="the repo folder (default: this script's repo)")
    parser.add_argument("--handover", type=Path, default=HANDOVER,
                        help=f"the folder with the model, classifier, index and run zips (default: {HANDOVER})")
    parser.add_argument("--local", type=Path, default=None,
                        help="the working folder that holds the files only the laptop has: data/sft_v2_*.jsonl and "
                             "the red-team run folders (default: --repo)")
    parser.add_argument("--adapters", type=Path, default=ADAPTERS,
                        help=f"the folder that holds the adapter {ADAPTER} (default: {ADAPTERS})")
    parser.add_argument("--out", type=Path, help=f"the folder to write {ZIP_NAME} and {LARGE_NAME}/ into")
    parser.add_argument("--dry-run", action="store_true",
                        help="print every file with its size and both totals; write nothing")
    args = parser.parse_args(argv)
    if args.out is None and not args.dry_run:
        parser.error("give --out FOLDER, or --dry-run")

    plan = make_plan(args.ref, args.repo, args.handover, args.local or args.repo, args.adapters)
    report(plan)
    if plan.missing:
        print("Nothing written: some files are missing.", file=sys.stderr)
        return 1
    if plan.zip_size > ZIP_LIMIT:
        print(f"STOP: {ZIP_NAME} would be {plan.zip_size:,} bytes, over the {ZIP_LIMIT:,} limit, even without the "
              "classifier. Nothing written. Move something from part 1 to part 2 in this script.", file=sys.stderr)
        return 1
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0
    bundle, large = args.out / ZIP_NAME, args.out / LARGE_NAME
    for target in (bundle, large):
        if target.exists():
            print(f"Nothing written: {target} is already there. Delete it or give another --out.", file=sys.stderr)
            return 1
    args.out.mkdir(parents=True, exist_ok=True)
    with bundle.open("wb") as sink:
        write_zip(plan.zip_entries, sink, TOP_FOLDER)
    if bundle.stat().st_size > ZIP_LIMIT:  # the measured size said it fits; never leave an oversized zip behind
        size = bundle.stat().st_size
        bundle.unlink()
        print(f"STOP: {ZIP_NAME} came out at {size:,} bytes, over the {ZIP_LIMIT:,} limit. Deleted it.", file=sys.stderr)
        return 1
    write_large(plan, large)
    print(f"Wrote {bundle} ({bundle.stat().st_size:,} bytes) and {large}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
