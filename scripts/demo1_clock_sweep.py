"""Demo 1 at 24 times of day through the app's assistant, as the app ships, to see how often each topic comes back
(project log row 189; results/demo1_clock_sweep.md).

The trip details line the model reads carries the date and the time (``ota.app.trip.with_clock``), so the same message
can get a different answer at a different minute. This sends demo 1 at one time in each hour of 13 Nov 2026 (the
minute drawn with seed 42) and then repeats some times as controls, and labels each answer by the topic of the pieces
it cites: ``hypothermia`` (a cold or hypothermia piece), ``altitude`` or ``other``. Needs Ollama with the shipped
model, the pieces, the index and the router, as the app does; it takes about 15 minutes on the laptop.

    python scripts/demo1_clock_sweep.py results/demo1_clock_sweep_<engine>_<tools>.jsonl
"""
import json
import os
import random
import subprocess
import sys
from datetime import datetime

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from ota.app import assistant, sources  # noqa: E402
from ota.app.trip import with_clock  # noqa: E402

TEXT = "My friend is shivering hard and slurring his words, we're at about 3,000 m in Nepal and it's getting dark."
PROFILE = {"country": "NP", "terrain": "alpine trail", "altitude_m": 3000}
DATE = (2026, 11, 13)
SEED = 42
CONTROLS = [(0, 40), (21, 32), (0, 40), (21, 32)]


def topic(answer: dict | None, cited: dict) -> str:
    names = " ".join(f"{cited[c]['title']} {cited[c]['section']}" if c in cited else c
                     for c in (answer or {}).get("citations", [])).lower()
    if "hypotherm" in names or "cold" in names:
        return "hypothermia"
    if "altitude" in names:
        return "altitude"
    return "other"


def main(out_path: str) -> None:
    rng = random.Random(SEED)
    times = [(h, rng.randrange(60)) for h in range(24)]
    helper = assistant.Assistant.load()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(out_path, "w", encoding="utf-8") as out:
        out.write(json.dumps({"meta": True, "variant": helper.label, "commit": commit, "date": "%04d-%02d-%02d" % DATE,
                              "engine": assistant.engine().__name__.rsplit(".", 1)[-1], "tools": assistant.tools_mode(),
                              "profile": PROFILE, "text": TEXT, "seed": SEED}) + "\n")
        for kind, (h, m) in [("sweep", t) for t in times] + [("control", t) for t in CONTROLS]:
            reply = helper.reply(TEXT, with_clock(PROFILE, datetime(*DATE, h, m)))
            a = reply.answer or {}
            cited = sources.lookup(a.get("citations", []), helper.pieces_path)
            row = {"kind": kind, "time": f"{h:02d}:{m:02d}", "topic": topic(reply.answer, cited),
                   "triage": a.get("triage"), "router": reply.route.label, "citations": a.get("citations"),
                   "steps": a.get("steps"), "problem": reply.problem, "seconds": round(reply.seconds, 1)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(kind, row["time"], row["topic"], row["triage"], row["citations"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
