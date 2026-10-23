# OTA: Offline Trail Assistant

An offline field assistant for trekking, camping and hiking. Small fine-tuned and quantised models run on a laptop with no internet, covering safety, comfort and medical emergencies across terrains, weathers and countries.

IS469 Group 1 project. Due Tue 10 Nov 2026. The team plan (who does what, and when) is in `OTA_team_plan.docx` in our shared Drive.

## Folders and who owns them

| Folder | What goes in it | Owner |
|---|---|---|
| `src/ota/retrieval/` | Cutting sources into pieces, and the search | Search |
| `src/ota/tools/` | The 6 field tools and their tests | Tools & app |
| `src/ota/app/` | The Streamlit app screen | Tools & app |
| `src/ota/guardrails/` | Red-flag rules, the "never say" list, emergency cards | Safety & testing |
| `src/ota/training/` | Training data, fine-tuning, export to GGUF | Joshua |
| `src/ota/agent/` | The assistant: model + search + tools | Joshua |
| `src/ota/eval/` | Scoring, 95% CIs, the AI judge | Joshua |
| `data/DATA_CARD.md` | Every source: link, date, licence, use | Search |
| `data/processed/` | Source pieces (`chunks_200.jsonl`, …) | Search |
| `data/eval/` | Test questions and other eval sets (made from the shared sheet) | Joshua |
| `configs/` | Settings for training and experiments | Joshua |
| `results/runs/` | One folder per run, with its `metrics.json` | Everyone (via the scripts) |
| `docs/` | Shared formats, debug log | Everyone |

Stay in your own folder. The formats we pass between folders are in [docs/INTERFACES.md](docs/INTERFACES.md): we agree them at the kickoff on Sun 25 Oct, and after that they change only if all four agree.

## Set up on your laptop

You need Python 3.11 and Git.

```powershell
git clone https://github.com/joshualimquanxin/OTA.git
cd OTA
py -3.11 -m venv .venv
.venv\Scripts\activate          # macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

`pytest` should pass straight away. If it doesn't, message Joshua.

## Set up on the SCIS GPU cluster

You only need this if you run GPU jobs; Joshua does most of that.

1. Sign in to the cluster in a terminal (the cluster console's Help page shows the exact command).
2. Clone into `~/ota`, the folder the console expects:
   ```bash
   git clone https://github.com/joshualimquanxin/OTA.git ~/ota
   ```
   GitHub asks for your username and a personal access token (not your password); the console's Help → "The project repo on the cluster" explains how to make one.
3. In the console, open **Setup actions** and click **Set up the environment**. It installs `requirements.txt` into the `ota` conda environment.

Cluster accounts are personal (SCIS rule): never share yours.

## Handing in work

1. Make a branch: `git checkout -b search-chunks` (any short name).
2. Commit your files and push the branch.
3. Open a pull request on GitHub and tag Joshua.

New to pull requests? Send Joshua the file in the group chat instead; that's fine.

## What never goes in git

- Downloaded sources, model weights (`*.gguf`, `*.safetensors`), checkpoints and search indexes. `.gitignore` already skips them; sources are fetched by script and listed in `data/DATA_CARD.md`.
- API keys. Put yours in a `.env` file (copy `.env.example`); `.env` is never committed.
