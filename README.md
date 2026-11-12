# OTA: Offline Trail Assistant

A trail and first-aid assistant that runs on a phone in flight mode: a Galaxy S24 Ultra, with Ollama and the app in Termux and the screen in Chrome (a laptop with Wi-Fi off is the fallback). You type what's happening ("Snake bit my ankle, we're 2 hours from the trailhead in Malaysia") and it tells you what to do now, with a source for every step. Under the hood: a small fine-tuned model (Qwen3.5-2B as a q8_0 GGUF in Ollama, chosen by our E1 rules), meaning search over trusted first-aid and survival manuals that adds each topic's first-aid steps, seven tools the model can call (that search and six field tools: emergency numbers, daylight, heat index, wind chill, water plan and casualty report), and a safety layer in front of and behind the model (red-flag rules and a triage classifier).

IS469 (Gen AI with LLMs), section G2, team 1; due Fri 13 Nov 2026, the day we present. Team: Joshua (model and lead), Xavier (search), Nixon (tools and app), Darren (safety and testing).

To run OTA or check a result, read **Reproduce** next. Everything from "How the team worked" on is the project's own record, kept as it was used.

## Reproduce

For someone marking the project. Nothing here needs our team, our Google Drive or our cluster. **[docs/SETUP.md](docs/SETUP.md) goes from a blank Windows laptop, or a blank Android phone, to the first answer, one step at a time.**

**Where everything is.** The submission has two parts, because eLearn takes files up to about 146 MB:

| Part | Where | What is in it |
|---|---|---|
| `OTA_submission.zip` (about 100 MB) | eLearn | One folder, `OTA`: the code exactly as in git, and the smaller files git never holds, each already in its place. These are the pieces the search reads (`data/processed/chunks_400.jsonl`), the search index (`data/index/`), the triage classifier (`models/router/20261104_router_4089ec/`), the training conversations (`data/sft_v2_train.jsonl`, `data/sft_v2_val.jsonl`) and the two red-team run folders |
| `OTA_large_files` (2.3 GB) | [the shared OneDrive folder](https://smu-my.sharepoint.com/:f:/g/personal/joshua_lim_2024_computing_smu_edu_sg/IgCcH7uvdyO1QZrffUgt3DK0AQmDQ64MbX12AJdFTmCaAP8?e=FpHWOZ) | `ota-qwen35-q8_0.gguf`, the model (2.0 GB; it goes in `OTA/models/`); `results_runs_7Nov.zip` and `results_runs_router_v2_7Nov.zip`, the 110 saved run folders (unzip into `OTA`); `adapter_20261030_e1-sft_184c1a.zip`, the LoRA adapter the model file was made from (unzip into `OTA`); and a `README.txt` that says the same |
| The source PDFs | Their publishers | Not in either part: some are copyrighted and not ours to hand on. [data/DATA_CARD.md](data/DATA_CARD.md) gives each one's public link and licence. Only cutting the pieces again needs them (`python -m ota.retrieval.chunk`), and the pieces are in the zip |

**You need:** a Windows laptop, Python 3.12 and Ollama, and internet for the setup only. No GPU, no API key and no account for levels 1 to 3.

Four levels, each typed in PowerShell in the `OTA` folder:

| Level | What it shows | Command | Needs | Time |
|---|---|---|---|---|
| 1 | **Run the app** with the internet off | `$env:HF_HUB_OFFLINE = "1"; .venv\Scripts\streamlit run src/ota/app/ui.py` | The zip and the model file: SETUP.md, Part A | Setup about half an hour, mostly downloads (our estimate), then 20 to 45 s an answer |
| 2 | **Re-score saved runs**: the numbers come out of the saved answers again, with no model | `.venv\Scripts\python -m ota.eval.score --run results/runs/20261111_dev_696f4b` | The zip alone: SETUP.md, Part A, steps 1, 2, 4 and 7 to 9. No Ollama, no model file | A few seconds |
| 3 | **Regenerate answers** with the shipped model, then score them | `.venv\Scripts\python -m ota.eval.harness --eval-set data/eval/core_qa.jsonl --model e1-sft-qwen35-2b-q8 --limit 5` | Level 1's setup | A few minutes for 5 questions; about an hour for all 117 (leave out `--limit 5`; estimated from 20 to 45 s an answer) |
| 4 | **Retrain** the model | `python3 -m ota.training.train_sft --config configs/train_lora_r16_qwen35_2b.yaml --resume auto` | The zip, on a Linux machine with one GPU (this config was submitted on 48 GB cards) | Hours |

- **Level 2**, as written, scores the red-team run behind `results/redteam_summary.md` (14 of 20 passed) and rewrites its `metrics.json` with the values already there. For the other results, first unpack the run folders from the shared OneDrive folder (SETUP.md, A6: two `tar` lines). Then `.venv\Scripts\python -m ota.eval.score --run results/runs/20261103_e1_f0ad1a --baseline results/runs/20261103_e1_f69bec` scores the shipped model's run on the 117 test questions, and `.venv\Scripts\python -m ota.eval.retrieval --rescore` scores the search experiment (E4) and writes `results/e4_summary.md` again, unchanged. All three were checked on 12 Nov with the folders that are handed in. `results/*.md` are the summaries, and each result row in [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md) names the run folders it was read from.
- **Level 3** writes a new folder under `results/runs/` and prints each question's triage and time. It runs the q8_0 file through Ollama on your laptop. The report's E1 numbers were generated on the cluster from the same fine-tuned model before it was turned into that file, so the answers may not be word for word the same.
- **Level 4** is how the model was made, on the university's GPU cluster ([models/MODEL_CARD.md](models/MODEL_CARD.md)). The training conversations it reads are in the zip, so it needs no API key: only `pip install -r requirements.txt` and the base model, `Qwen/Qwen3.5-2B`, from Hugging Face (public; `hf download Qwen/Qwen3.5-2B`). The first full training run (Qwen3-1.7B, on an A40) took 3 h 31 min. `python3 -m ota.training.export_gguf --adapter models/adapters/<your run> --quant q8_0 --name ota-qwen35` then turns the adapter into the GGUF file; it needs llama.cpp, as "Running things" below says. To skip the training, unzip our adapter from the shared OneDrive folder and export that, or answer with it through the `e1-sft-qwen35-2b` variant in `configs/eval_models.yaml`.
- **Making the training conversations again is optional**, and it is the only step that needs a paid API key (`OPEN_ROUTER_KEY` in `.env`, for the teacher model): `python -m ota.training.make_sft_data --config configs/sft_data.yaml`. It also reads two public tool-use datasets; their download lines are in `configs/sft_data.yaml`. The teacher's replies may not come out word for word the same, which is why the conversations we trained on are in the zip.
- **The tests** (optional): `.venv\Scripts\python -m pip install openai==3.40.0`, then `$env:PYTHONIOENCODING = "utf-8"; .venv\Scripts\python -m pytest -q`, about five minutes. Some tests also read the Qwen3-1.7B tokenizer; its one download line is under "Data and models" below. From the zip, one test fails because of what is handed in, not because of the code: `test_the_repo_config_plans_120_questions_in_blocks_of_30` reads the cleaned text of the sources, which we don't hand on. On our laptop, with that text, every test passes. We have not run the whole suite on a second machine from the zip.

## Where things are written down

| File | What |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | From a blank laptop or phone to the first answer, one step at a time |
| [docs/HANDOVER.md](docs/HANDOVER.md) | The tasks from Sat 7 Nov to Fri 13 Nov: who, what, when it's done, how to try it |
| [docs/INTERFACES.md](docs/INTERFACES.md) | The formats we pass between folders. Draft until Mon 26 Oct; after that, changed only if all four agree |
| [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md) | What we've done, what's next, and why we chose each thing over the alternatives |
| [docs/DEBUG_LOG.md](docs/DEBUG_LOG.md) | Every real problem we hit and how we fixed it (report appendix B) |
| [docs/CONTRIBUTIONS_LOG.md](docs/CONTRIBUTIONS_LOG.md) | Who did what, with links, for the contribution statements |
| [data/DATA_CARD.md](data/DATA_CARD.md) | Every source: link, date, licence, what we use it for |
| [models/MODEL_CARD.md](models/MODEL_CARD.md) | The model: base, data, method, evaluation, limits |
| `configs/` | Training and data settings, and `eval_*.yaml`: the margins and targets fixed before each experiment ran |

## How the team worked

From here on, this README is the record of how the four of us worked. It was written for us during the project and is kept as it was used, so it speaks to a teammate ("your tasks"), and it names our shared Google Drive folder and the university's GPU cluster. A marker needs neither: everything is in "Reproduce" above.

From Sat 7 Nov (the handover), Xavier, Nixon and Darren built the last pieces, ran their own studies and wrote the report; each task, its deadline and how we knew it was done are in [docs/HANDOVER.md](docs/HANDOVER.md). [AGENTS.md](AGENTS.md) is the briefing a teammate's AI coding agent read first. The team plan (who did what, and when) was `OTA_team_plan.docx` in the Drive folder.

### Folders and who owns them

| Folder | What goes in it | Owner |
|---|---|---|
| `src/ota/retrieval/` | Cutting sources into pieces, and the search | Xavier |
| `src/ota/tools/` | The 7 tools the model calls (the manual search and the 6 field tools) and their tests | Nixon |
| `src/ota/app/` | The Streamlit app screen | Nixon |
| `src/ota/guardrails/` | Red-flag rules, the "never say" list, emergency cards | Darren (lists and cards), Joshua (code) |
| `src/ota/training/` | Training data, fine-tuning, export to GGUF | Joshua |
| `src/ota/agent/` | The assistant: model + search + tools, and the system prompt | Joshua |
| `src/ota/eval/` | Scoring, 95% CIs, the AI judge | Joshua |
| `data/DATA_CARD.md` | Every source: link, date, licence, use | Xavier |
| `data/processed/` | Source pieces and cleaned text (not in git; shared through Drive) | Xavier |
| `data/eval/` | Test questions and other eval sets (made from the shared sheet) | Joshua |
| `configs/` | Settings for training, data and experiments | Joshua |
| `results/runs/` | One folder per run, with its `metrics.json` | Everyone (via the scripts) |
| `docs/` | Shared formats, project log, debug log, contributions log | Everyone |

Stay in your own folder. The formats we pass between folders are in [docs/INTERFACES.md](docs/INTERFACES.md). The Search, Tools and app folders each have a README with what is already there and your tasks in order.

### Set up on your laptop

You need Python 3.12 (3.11 also worked) and Git.

```powershell
git clone https://github.com/joshualimquanxin/OTA.git
cd OTA
py -3.12 -m venv .venv
.venv\Scripts\activate          # macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pip install openai==3.40.0      # the teacher and judge tests import it; the app does not need it
pytest
```

`pytest` should pass (about two minutes). The first run needs the search embedder and the tokenizers in the Hugging Face cache: download them once with internet (see "Data and models"), then set `HF_HUB_OFFLINE=1`.

### Data and models

- **Sources:** the PDFs are in the Drive folder's `sources` subfolder, each named by its ID in [data/DATA_CARD.md](data/DATA_CARD.md) (`ifrc2025.pdf`), with the chunker's settings for each in `data/sources.yaml`. Copy that folder into `data/raw/`, or run the chunker with `--raw` pointing at it. Nothing in `data/raw/` or `data/processed/` goes to GitHub.
- **Pieces and cleaned text:** made by the chunker (`python -m ota.retrieval.chunk`; Xavier runs it in task S2) and shared in `sources/processed` in Drive. Copy **both** the pieces (`chunks_*.jsonl`) and the cleaned text (`*.txt`) into `data/processed/` if you don't run the chunker yourself; one test reads the cleaned text. The search saves its index in `data/index/` (not in git) and rebuilds it when the pieces change.
- **Run folders:** the handover zip's `results/runs/` has the folders behind `results/*.md` (E1, E3, E4, E6, E7, J). Unzip it into `results/` (not in git). Use those folders, not a local `results/runs` from another checkout: the same folder name can hold a different run, and E4's rescore then gives a different table.
- **Handover files:** the Drive `handover/` folder has the shipped GGUF (`models/ota-qwen35-q8_0.gguf`), the triage classifier (`models/router/20261104_router_4089ec/`) and the saved index; the pieces are in `sources/processed`. Copy them into `models/`, `models/router/`, `data/processed/` and `data/index/`; the `handover/README.txt` lists everything.
- **Base models:** `Qwen/Qwen3-1.7B`, `ibm-granite/granite-4.0-1b` and `Qwen/Qwen3.5-2B` from Hugging Face, all fine-tuned with the same recipe (project log row 81); Qwen3.5-2B ships (row 159). The cluster downloads them through the console (Setup actions). On a laptop the tests only need Qwen3-1.7B's tokenizer: `hf download Qwen/Qwen3-1.7B tokenizer.json tokenizer_config.json vocab.json merges.txt config.json`; the app also needs `Qwen/Qwen3.5-2B`'s.
- **Our fine-tuned model:** a GGUF file in `models/` (not in git), built into Ollama with `ollama create ota-qwen35-q8 -f models/Modelfile.qwen35.q8_0`. On the phone, use the `.phone` twin, which adds the thread count; `docs/SETUP.md` (Part B) sets a phone up from nothing, and `docs/WIFI_OFF_TEST.md` is the test's run sheet. The Qwen3-1.7B files (`ota-q8`, `ota-q4`, `ota-f16`) are the ones E3 measured.

### Running things

What exists:

```powershell
pytest                                                                    # all tests
python -m ota.training.draft_triage --config configs/triage_drafts.yaml   # the 480 triage drafts (needs GROQ_API_KEY in .env)
python -m ota.training.make_sft_data --config configs/sft_data.yaml --limit 14  # SFT conversations, trial run: a piece from each source (needs the pieces, OPEN_ROUTER_KEY in .env and pip install -r requirements-drafting.txt)
python -m ota.retrieval.chunk --raw "G:\My Drive\IS469 G2T1 OTA\sources"   # cut the sources into pieces, data/processed/
python -m ota.retrieval.search "snake bit my ankle" --country MY            # search the pieces
python -m ota.eval.build_sets --sheet data/eval/sheet   # the eval sets from the sheet's CSV exports (File > Download > CSV, one tab at a time)
python -m ota.eval.harness --eval-set data/eval/<set>.jsonl --model <variant> --generate-only   # answer an eval set with one variant into a run folder (the console's eval job; without --generate-only it also scores)
python -m ota.eval.retrieval --rescore                                     # re-score the saved E4 searches into results/e4_summary.md
python -m ota.eval.score --run results/runs/<run> --eval-set data/eval/core_qa.jsonl   # score a run folder into metrics.json (--table DIR... prints the results table)
python -m ota.tools emergency_contacts country_code=NP                     # run one tool
streamlit run src/ota/app/ui.py                                            # the app screen (run from the repo root)
python -m ota.eval.e1_report <E1 run folders>      # results/e1_summary.md; e3_report, e6_report and e7_report do the same for E3, E6 and E7
python -m ota.eval.taxonomy <scored run folders>   # the failure-cause counts in results/failure_taxonomy.md
python -m ota.eval.peak_ram --out <file.json> -- <command>   # peak RAM of Ollama's model process while a command runs
```

A saved run's `metrics.json` is reproduced with the same `--baseline` it was scored with: for `20261103_e1_f0ad1a`, add `--baseline results/runs/20261103_e1_f69bec`. The JSON values should match; the file's formatting may differ.

"The console" below is the team's own job launcher for the SCIS cluster, kept in a separate private repo. Nothing in the Reproduce section needs it: each console job runs one of the commands shown here.

Training runs on the cluster from the console: "SFT training (LoRA)" with `configs/train_lora_r16.yaml` (`configs/sft_smoke.yaml` is the plumbing test). The eval harness's three commands are above: `ota.eval.build_sets` builds the sets, `ota.eval.harness` answers a set with one variant (the console's eval job runs it on the cluster with `--generate-only`), and `ota.eval.score` scores a run folder. The triage classifier trains with `python3 -m ota.training.train_router --config configs/train_router.yaml` (the shipped one is `models/router/20261104_router_4089ec`, row 127). The GGUF export is `python3 -m ota.training.export_gguf --adapter <models/adapters/...> --quant <q4_k_m or q8_0 or f16> [--name ota-granite]`. It writes `models/ota-<quant>.gguf`, or `models/<name>-<quant>.gguf` with `--name`, and prints the file's size and sha256. It needs the base's weights at the commit in the training run's `env.txt`, and `LLAMA_CPP_DIR` set to a llama.cpp source tree with the same release's `llama-quantize` in `bin/` or `build/bin/`.

Seeds are 42 everywhere (training, data generation, bootstrap). Every run writes `results/runs/<date>_<experiment>_<hash>/` with its `config.yaml`, `env.txt` and `metrics.json`, and every number in the report comes from a `metrics.json`.

### Set up on the SCIS GPU cluster

Only for running GPU jobs; Joshua ran most of them.

1. Sign in to the cluster in a terminal (the cluster console's Help page shows the exact command).
2. Clone into `~/ota`, the folder the console expects:
   ```bash
   git clone https://github.com/joshualimquanxin/OTA.git ~/ota
   ```
   GitHub asks for your username and a personal access token (not your password); the console's Help → "The project repo on the cluster" explains how to make one.
3. In the console, open **Setup actions** and click **Set up the environment**. It installs `requirements.txt` into the `ota` conda environment.

Cluster accounts are personal (SCIS rule): never share yours.

### How we handed in work

1. A branch per task: `git checkout -b search-chunks` (any short name).
2. Commit the files and push the branch.
3. A pull request on GitHub, reviewed by a teammate and merged by Joshua.

A teammate new to pull requests could send the file in the group chat instead. Data files (pieces, cleaned text, recordings, emergency cards) went to the Drive folder, not to GitHub.

### What never goes in git

- Downloaded sources, the pieces cut from them, model weights (`*.gguf`, `*.safetensors`), checkpoints and search indexes. `.gitignore` already skips them; sources are listed in `data/DATA_CARD.md` and shared through Drive.
- Run folders in `results/runs/`. Their answers and traces quote the manuals, so they stay in the console's backup on the laptop; the results go in `results/*.md` and the report.
- API keys. Put yours in a `.env` file (copy `.env.example`); `.env` is never committed.
