"""Run folders: ``results/runs/<YYYYMMDD>_<experiment>_<hash>/`` (doc 08 §4, docs/INTERFACES.md).

A run's name says the day it started, its experiment, and a short hash of its
settings and data. Training uses this module to pick up an unfinished run after
the cluster pauses a job (``--resume auto``); the eval harness can use it to name
its own runs.

A run is finished once its ``metrics.json`` exists, so that file is written
last. Checkpoints live in ``<run>/checkpoints/checkpoint-<step>/``, where the
cluster console looks for them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import socket
import subprocess
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

RUNS_DIR = Path("results/runs")
CHECKPOINTS = "checkpoints"
METRICS = "metrics.json"
ENV = "env.txt"
_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
_LIBRARIES = ("torch", "transformers", "peft", "trl", "accelerate", "datasets")
# Models whose repositories hold Python that runs under this account as they load (project log row 84), each at the
# one commit that was read. Moving a model to a newer commit means reading the new code first.
REVIEWED_CODE = {"LiquidAI/LFM3-1.7B": "ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"}


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_hash(settings: Mapping[str, Any], data_files: Iterable[str | os.PathLike[str]]) -> str:
    """Six hex characters from a config file's settings and the contents of the data files.

    Key order doesn't matter, so the same config always gets the same hash. Any
    change to what the config file says, or to the data, gives a new one, so a run
    never continues with different settings or data. Pass the settings as written,
    not with code defaults filled in, so that updating the code doesn't strand a
    paused run.
    """
    text = json.dumps(settings, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(text.encode("utf-8"))
    for path in data_files:
        digest.update(file_sha256(path).encode("ascii"))
    return digest.hexdigest()[:6]


# --------------------------------------------------------------------- choosing the run folder
@dataclass(frozen=True)
class RunChoice:
    run_dir: Path
    resume_from: Path | None = None  # the checkpoint to continue from; None for a fresh start
    skipped: list[Path] = field(default_factory=list)  # half-saved checkpoints in that run


def is_finished(run_dir: str | os.PathLike[str]) -> bool:
    return (Path(run_dir) / METRICS).is_file()


def _is_complete(checkpoint: Path) -> bool:
    """Hugging Face writes trainer_state.json after the weights, optimizer and
    random state, so a checkpoint whose trainer_state.json reads back is whole."""
    try:
        state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(state, dict)


def _checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    folder = run_dir / CHECKPOINTS
    if not folder.is_dir():
        return []
    found = []
    for entry in folder.iterdir():
        match = _CHECKPOINT_RE.match(entry.name)
        if match and entry.is_dir():
            found.append((int(match.group(1)), entry))
    return sorted(found)


def latest_checkpoint(run_dir: str | os.PathLike[str]) -> Path | None:
    """The newest complete checkpoint of a run, or None."""
    complete = [path for _, path in _checkpoints(Path(run_dir)) if _is_complete(path)]
    return complete[-1] if complete else None


def choose_run(
    runs_dir: str | os.PathLike[str],
    experiment: str,
    digest: str,
    *,
    today: str,
    resume: bool = True,
    in_progress: Callable[[Path], bool] | None = None,
    finished: Callable[[Path], bool] = is_finished,
) -> RunChoice:
    """The run folder a job should use.

    With ``resume``, continue the newest unfinished run with this experiment and
    hash that has a complete checkpoint. Runs from any day count, because a
    requeued job can restart after midnight. Half-saved checkpoints (the job
    stopped while writing them) are skipped but left alone: training writes that
    folder again when it gets back to the step.

    Otherwise start a new folder named after ``today`` (``YYYYMMDD``), with -2,
    -3, ... added when the name is taken. A finished run is never continued.

    Training needs nothing more: progress means a complete checkpoint and
    finished means ``metrics.json`` exists. A job that has no checkpoints (the
    eval harness) passes its own meaning: ``in_progress(run_dir)`` says the run
    has something worth continuing, and ``finished(run_dir)`` says it is done and
    must be left alone. A run is then continued when the first is true and the
    second false; ``resume_from`` is None and ``skipped`` is empty.
    """
    runs_dir = Path(runs_dir)
    if resume and runs_dir.is_dir():
        pattern = re.compile(rf"^(\d{{8}})_{re.escape(experiment)}_{re.escape(digest)}(?:-(\d+))?$")
        candidates = []
        for entry in runs_dir.iterdir():
            match = pattern.match(entry.name)
            if match and entry.is_dir() and not finished(entry):
                candidates.append(((match.group(1), int(match.group(2) or 1)), entry))
        for _, run_dir in sorted(candidates, reverse=True):
            if in_progress is not None:
                if in_progress(run_dir):
                    return RunChoice(run_dir)
                continue
            checkpoint = latest_checkpoint(run_dir)
            if checkpoint is None:
                continue
            skipped = [path for _, path in _checkpoints(run_dir) if not _is_complete(path)]
            return RunChoice(run_dir, checkpoint, skipped)

    base = f"{today}_{experiment}_{digest}"
    name, number = base, 1
    while (runs_dir / name).exists():
        number += 1
        name = f"{base}-{number}"
    return RunChoice(runs_dir / name)


# --------------------------------------------------------------------- files that describe a run
def _tidy(value: Any) -> Any:
    """Round floats to 4 decimal places; JSON has no NaN or infinity, so those become text."""
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {key: _tidy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tidy(item) for item in value]
    return value


def write_metrics(run_dir: str | os.PathLike[str], data: Mapping[str, Any]) -> Path:
    """Write ``metrics.json`` in the form the console reads (its docs/metrics_json_format.md).

    Its presence marks the run finished, so write it last. It goes to a temporary
    name first, so a job stopped mid-write never leaves half a file behind.
    """
    path = Path(run_dir) / METRICS
    temporary = path.with_name(METRICS + ".tmp")
    text = json.dumps(_tidy(dict(data)), indent=2, ensure_ascii=False, allow_nan=False)
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def write_env(run_dir: str | os.PathLike[str], info: Mapping[str, Any]) -> None:
    """``env.txt``: one ``key: value`` line each, written when a run starts."""
    lines = "".join(f"{key}: {value}\n" for key, value in info.items())
    (Path(run_dir) / ENV).write_text(lines, encoding="utf-8")


def read_env(run_dir: str | os.PathLike[str]) -> dict[str, str]:
    """``env.txt`` back as a mapping."""
    lines = (Path(run_dir) / ENV).read_text(encoding="utf-8").splitlines()
    return dict(line.split(": ", 1) for line in lines if ": " in line)


def add_resume_note(run_dir: str | os.PathLike[str], note: str) -> None:
    """Add ``resume_<n>: <note>`` to env.txt each time the run continues. A resumed
    job can land on another node or GPU, which matters for speed and memory."""
    path = Path(run_dir) / ENV
    existing = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    number = sum(line.startswith("resume_") for line in existing) + 1
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"resume_{number}: {note}\n")


def _run(argv: list[str]) -> str:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _git_commit() -> str:
    commit = _run(["git", "rev-parse", "--short", "HEAD"])
    if not commit:
        return "unknown"
    if _run(["git", "status", "--porcelain", "--untracked-files=no"]):
        return f"{commit} (with uncommitted changes)"
    return commit


def _gpu_info() -> dict[str, str]:
    try:
        import torch
    except ImportError:
        return {"gpu_name": "none"}
    if not torch.cuda.is_available():
        return {"gpu_name": "cpu"}
    props = torch.cuda.get_device_properties(0)
    info = {
        "gpu_name": props.name,
        "gpu_memory_gb": f"{props.total_memory / 1024**3:.1f}",
        "cuda": torch.version.cuda or "unknown",
        "bf16_supported": str(torch.cuda.is_bf16_supported(including_emulation=False)),
    }
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if driver:
        info["driver"] = driver.splitlines()[0].strip()
    return info


def load_settings(model: str, revision: str | None = None) -> dict:
    """``from_pretrained``'s version settings for a model. Only a model on REVIEWED_CODE, at
    its reviewed commit, may run the Python in its repository; any other that needs to
    stops at the load, because transformers refuses it."""
    reviewed = REVIEWED_CODE.get(model)
    if reviewed and revision in (None, reviewed):
        return {"revision": reviewed, "trust_remote_code": True}
    return {"revision": revision}


def model_revision(model: str, revision: str | None = None) -> str:
    """The commit of a Hugging Face model in this machine's cache (the version a job
    loads offline), so a run says exactly which model it used. "unknown" for a local
    folder or a model that isn't in the cache."""
    from huggingface_hub import try_to_load_from_cache

    try:
        found = try_to_load_from_cache(model, "config.json", revision=revision or REVIEWED_CODE.get(model))
    except ValueError:  # not a Hugging Face name, e.g. a folder path
        return "unknown"
    return Path(found).parent.name if isinstance(found, str) else "unknown"


def environment_info() -> dict[str, str]:
    """Where and with what a run ran, for env.txt: machine, GPU, library versions, git commit."""
    info = {
        "node": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "none"),
        "python": platform.python_version(),
    }
    for name in _LIBRARIES:
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = "not installed"
    info.update(_gpu_info())
    info["git_commit"] = _git_commit()
    return info
