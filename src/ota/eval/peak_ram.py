"""Peak RAM of Ollama's model process while a command runs (E3's memory column, project log row 157).

``python -m ota.eval.peak_ram --out <file.json> -- <command ...>`` runs the command and, every second until it ends,
reads the memory of every Ollama model process: ``ollama runner`` on Windows and Linux, ``llama-server`` in newer
builds and on the phone. On Windows the number is the process's ``PeakWorkingSet``, which Windows itself keeps as
the most physical memory the process ever held, so a peak between two reads isn't missed; elsewhere it is the
largest resident size seen. One last read is taken after the command ends, while Ollama still holds the model.
The file records the peak in bytes and GB (10^9 bytes), each process seen, how many reads were taken, the command
and its exit code, which is also this command's exit code.

It needs ``psutil``, which ``accelerate`` already installs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

GB = 10 ** 9


def is_runner(name: str, cmdline: Sequence[str]) -> bool:
    """Ollama's model process: ``llama-server``, or ``ollama`` started with ``runner``."""
    name = name.lower()
    if "llama-server" in name:
        return True
    return "ollama" in name and "runner" in [part.lower() for part in cmdline[1:]]


def peak_bytes(memory) -> int:
    """Windows' own peak working set when psutil gives it, else the resident size now."""
    peak = getattr(memory, "peak_wset", None)
    return int(peak if peak is not None else memory.rss)


def read_runners(processes: Iterable) -> dict[int, dict]:
    """pid -> ``{"name", "cmdline", "bytes"}`` for each Ollama model process in ``processes`` (psutil's)."""
    found = {}
    for process in processes:
        try:
            info = process.info
            name, cmdline = info.get("name") or "", info.get("cmdline") or []
            if is_runner(name, cmdline):
                found[process.pid] = {"name": name, "cmdline": " ".join(cmdline),
                                      "bytes": peak_bytes(process.memory_info())}
        except Exception:      # a process that ended or can't be read between listing and reading
            continue
    return found


def merge(seen: dict[int, dict], now: dict[int, dict]) -> None:
    for pid, entry in now.items():
        if pid not in seen or entry["bytes"] > seen[pid]["bytes"]:
            seen[pid] = entry


def measure(command: Sequence[str], every: float = 1.0,
            list_processes: Callable[[], Iterable] | None = None) -> dict:
    """Run ``command`` and return the peak and how it was read."""
    if list_processes is None:
        import psutil
        list_processes = lambda: psutil.process_iter(["name", "cmdline"])  # noqa: E731
    seen: dict[int, dict] = {}
    reads = 0
    started = time.perf_counter()
    child = subprocess.Popen(list(command))
    while child.poll() is None:
        merge(seen, read_runners(list_processes()))
        reads += 1
        time.sleep(every)
    merge(seen, read_runners(list_processes()))
    reads += 1
    peak = max((entry["bytes"] for entry in seen.values()), default=None)
    return {"peak_ram_bytes": peak, "peak_ram_gb": None if peak is None else round(peak / GB, 3),
            "measure": "PeakWorkingSet of the Ollama model process (Windows), else the largest resident size seen",
            "processes": [{"pid": pid, **entry} for pid, entry in sorted(seen.items())],
            "reads": reads, "every_s": every, "seconds": round(time.perf_counter() - started, 1),
            "command": list(command), "exit_code": child.returncode}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.peak_ram",
                                     description="Run a command and record the peak RAM of Ollama's model process.")
    parser.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between reads (default 1)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        print("Error: give the command to run after --", file=sys.stderr)
        return 2
    result = measure(command, args.every)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    peak = "no Ollama model process seen" if result["peak_ram_gb"] is None else f"{result['peak_ram_gb']} GB"
    print(f"Peak RAM: {peak} ({result['reads']} reads). Written: {args.out.as_posix()}")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
