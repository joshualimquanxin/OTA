# AGENTS.md

Instructions for an AI coding agent working in this repo. The people you work for are students on a four-person team. Each of them is accountable for every line they hand in (course rule), so explain what you change in plain English, and keep each change small enough for them to read.

## When you're asked "what should I do?" or "what's next?"

1. **Find out who you are working for.** Use `git config user.name`, or ask.
   - `Xavier Teo` or `Xavier-Teo`: Xavier, Search
   - `nixonwong48`: Nixon, Tools & app
   - `darrenc01`: Darren, Safety & testing
   - `Joshua Lim Quan Xin` or `joshualimquanxin`: Joshua, model and lead
2. **Read `docs/HANDOVER.md`**: section 1 (dates), section 2 (who does what) and the person's own section (5 Xavier, 6 Nixon, 7 Darren, 11 Joshua). It has every task with what to build, when it is done, and how to try it.
3. **Work out where they are:**
   - `git pull` on `main` first
   - their branches and pull requests (`git branch -a`, `gh pr list`)
   - their lines in `docs/CONTRIBUTIONS_LOG.md`
   - which to-do tests still fail: `python -m pytest -q -rx tests/test_mcp.py tests/test_graph.py tests/test_gps.py`
   - whether the set-up in `docs/HANDOVER.md` section 3 is done on this laptop (`models/`, `data/processed/`, `data/index/`, `results/runs/` come from the Drive folder, not from git)
4. **Then propose the next concrete step**, with its deadline. Mention their report sections in the report doc (link in `docs/HANDOVER.md`), which are due Tue 10 Nov, and their review duty (section 2).

## The project in one paragraph

OTA (Offline Trail Assistant) is a first-aid and trail-safety assistant that runs on a phone with no internet. A safety layer first labels the message EMERGENCY, URGENT, ROUTINE or NON_MEDICAL (red-flag rules plus a small classifier) and shows the emergency number and card at once. Then a fine-tuned Qwen3.5-2B, served as a q8_0 GGUF by Ollama, answers through a tool-calling loop: it searches our licensed manuals (IFRC 2025, US Army ATP 3-50.21, CDC, WMS and others) and uses six field tools. The app is a Streamlit screen (`src/ota/app/ui.py`). Every result was read against a rule fixed before the run, and the rows of `docs/PROJECT_LOG.md` say which.

## Commands

```bash
python -m pytest -q                                   # all tests; on Windows set PYTHONIOENCODING=utf-8 first
streamlit run src/ota/app/ui.py                       # the app, from the repo root (needs Ollama with ota-qwen35-q8)
python -m ota.eval.harness --eval-set data/eval/<set>.jsonl --model <row of configs/eval_models.yaml>   # answer a set
python -m ota.eval.score --run results/runs/<folder>  # score a run folder
python -m ota.tools heat_index temp_c=33 rh=80        # try one tool
```

Set `HF_HUB_OFFLINE=1` once the tokenizer and the embedder are in the Hugging Face cache.

## Rules you must follow

They protect the numbers in the report (`docs/HANDOVER.md` section 4 says why).

1. **Anything that changes how an answer is made goes behind a setting that is off by default**, with a test that it gives the same results as today. Never switch one on by default yourself. (`OTA_ENGINE=langgraph` and `OTA_TOOLS=mcp` started that way; Joshua switched them on after the phone check, project log rows 185 and 186, so `OTA_ENGINE=loop` and `OTA_TOOLS=direct` now go back.)
2. **Don't edit any of these:**
   - the tool table or the system prompt (`src/ota/agent/prompt.py`)
   - the shared formats (`docs/INTERFACES.md`)
   - the eval sets in `data/eval/` (adding a new file is fine)
   - the decisions in `configs/eval_*.yaml`
   - `results/*.md`, `results/runs/`, `models/`
3. **Don't edit a test to make it pass.** The new tasks' to-do tests (`xfail(strict=True, raises=NotImplementedError)`) define "done". Delete a marker only when the code passes that test.
4. **The app makes no network call at run time.** Add no package without asking: it must be pinned in `requirements.txt` and install on the phone (Termux, Python 3.14, ARM).
5. **Never write first-aid steps from your own knowledge.** Medical text comes from our sources, word for word, with its source named.
6. **Never commit** `data/raw/`, `data/processed/`, `data/index/`, model files, `results/runs/` or `.env`.
7. **Work on a branch,** open a pull request to `main`, and ask the person's reviewer (`docs/HANDOVER.md` section 2) to review it. Never push to `main`.
8. **Stay in the person's own files** (`docs/HANDOVER.md` names them for each task). If a change needs someone else's file, say so, so they can be told in the group chat.
9. **Keep the logs:**
   - `docs/CONTRIBUTIONS_LOG.md`: a line per piece of work, in the person's name
   - `docs/DEBUG_LOG.md`: an entry per real problem fixed (symptom, cause, fix, how it was checked)
   - `docs/PROJECT_LOG.md`: a row per decision (what was chosen, the alternatives, why). Write a rule there before running anything it decides.
10. **Don't put agent or AI credit lines** (co-author trailers, "generated with" lines) in commits, pull requests or files. The work is the person's, and they are accountable for it.

## How to write

Plain English, short sentences, no jargon where a plain word works. Every number names where it comes from (a run folder, a `results/*.md` file, or a project log row). Every reference is one the person has opened.

## Where things are

| File | What it holds |
|---|---|
| `docs/HANDOVER.md` | The tasks from 7 Nov: who, what, when it is done, how to try it |
| `README.md` | Set-up, the folders and who owns them, how to run things |
| `docs/PROJECT_LOG.md` | Every decision and result, with the alternatives and the reason (rows 1 to 177 so far) |
| `docs/INTERFACES.md` | The shared formats: tool table, trip profile, run folders, tool-call log |
| `src/ota/*/README.md` | Each package: what is in it and how to try it |
| `results/*.md` | The results summaries the report quotes |
| `configs/eval_models.yaml` | Every model setup the harness can run, by name |
