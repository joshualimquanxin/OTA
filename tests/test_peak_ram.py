"""The peak RAM reader: which processes count, which number is read, and the command's exit code passed on."""
import json
import sys
from types import SimpleNamespace

import pytest

from ota.eval import peak_ram


class Process:
    def __init__(self, pid, name, cmdline, *, rss=100, peak_wset=None, fails=False):
        self.pid, self.info, self.fails = pid, {"name": name, "cmdline": cmdline}, fails
        self.memory = SimpleNamespace(rss=rss) if peak_wset is None else SimpleNamespace(rss=rss, peak_wset=peak_wset)

    def memory_info(self):
        if self.fails:
            raise ProcessLookupError("gone")
        return self.memory


@pytest.mark.parametrize("name, cmdline, counts", [
    ("llama-server.exe", ["llama-server.exe", "--model", "x.gguf"], True),
    ("ollama", ["ollama", "runner", "--model", "x"], True),
    ("ollama.exe", ["ollama.exe", "serve"], False),          # the server, not the model
    ("ollama app.exe", ["ollama app.exe", "--hide"], False),
    ("python.exe", ["python.exe", "runner"], False),
])
def test_only_ollamas_model_process_counts(name, cmdline, counts):
    assert peak_ram.is_runner(name, cmdline) is counts


def test_windows_peak_is_read_when_there_and_a_vanished_process_is_skipped():
    found = peak_ram.read_runners([Process(1, "llama-server.exe", ["llama-server.exe"], rss=5, peak_wset=9),
                                   Process(2, "llama-server", ["llama-server"], rss=7),
                                   Process(3, "llama-server", ["llama-server"], fails=True)])
    assert {pid: entry["bytes"] for pid, entry in found.items()} == {1: 9, 2: 7}


def test_the_largest_read_per_process_is_kept():
    seen = {}
    peak_ram.merge(seen, {1: {"name": "a", "cmdline": "", "bytes": 5}})
    peak_ram.merge(seen, {1: {"name": "a", "cmdline": "", "bytes": 3}, 2: {"name": "b", "cmdline": "", "bytes": 4}})
    assert {pid: e["bytes"] for pid, e in seen.items()} == {1: 5, 2: 4}


def test_measure_runs_the_command_and_reports_its_peak():
    processes = [Process(10, "llama-server", ["llama-server"], rss=2_500_000_000)]
    result = peak_ram.measure([sys.executable, "-c", "import sys; sys.exit(3)"], every=0.01,
                              list_processes=lambda: processes)
    assert result["exit_code"] == 3 and result["peak_ram_bytes"] == 2_500_000_000 and result["peak_ram_gb"] == 2.5
    assert result["reads"] >= 1 and result["processes"][0]["pid"] == 10


def test_no_model_process_gives_no_peak(tmp_path, monkeypatch):
    monkeypatch.setattr(peak_ram, "read_runners", lambda processes: {})
    out = tmp_path / "peak.json"
    assert peak_ram.main(["--out", str(out), "--every", "0.01", "--", sys.executable, "-c", "pass"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["peak_ram_bytes"] is None


def test_a_missing_command_stops(tmp_path, capsys):
    assert peak_ram.main(["--out", str(tmp_path / "p.json")]) == 2
    assert "after --" in capsys.readouterr().err
