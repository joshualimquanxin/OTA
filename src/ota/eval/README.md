# Eval harness (Joshua)

How we measure the assistant: the questions it is tested on, the checks on every answer, and the numbers with their 95% intervals that go into the report. This is step 1 of 5: scoring a finished run. Generating the answers comes next. The formats everything else reads are in [docs/INTERFACES.md](../../../docs/INTERFACES.md); the plan behind the numbers is `06_Experiment_and_Eval_Plan.md` in the console repo.

## What is here

| File | What it does | State |
|---|---|---|
| `stats.py` | Wilson intervals for rates, bootstrap intervals for means and percentiles, the paired difference between two runs, Cohen's kappa, the confusion matrix, per-class scores | Done |
| `checks.py` | The checks on one answer: valid format, right triage level, must-include actions, never-say phrases, citations, emergency number, tool calls; and the cause of a failure | Done |
| `sets.py` | Reads and writes the eval sets (`data/eval/*.jsonl`) and checks every item | Done |
| `draft_questions.py` | Drafts the 120 test questions and the 45 trick questions from our source sections (Claude Opus 5.5), checks each draft, and writes one CSV per sheet tab | Done |
| `screen_questions.py` | Has a second model (Claude Fable 5.1) read every drafted row against its source, flags rows by fixed rules, and draws the random sample of the rest that the team checks (decision 54) | Done |
| `build_sets.py` | Builds the sets from the shared sheet's CSV exports; skips rows marked DROP; with the check plan, reports what people found in the flagged rows and the sample | Done |
| `score.py` | Scores a run folder into `metrics.json`: rates and means with intervals, the paired comparison with a baseline, pooled escalation recall, the pre-registered verdict; it is also the command | Done |
| `table.py` | Lays several `metrics.json` files side by side as the report's results table | Done |
| `keys.py` | The metric names (the console registry's), which are rates, which are better lower, and the table's columns per experiment | Done |

## Draft the questions

```powershell
pip install -r requirements-drafting.txt
python -m ota.eval.draft_questions --config configs/draft_questions.yaml --limit 3
python -m ota.eval.draft_questions --config configs/draft_questions.yaml
```

It needs `ANTHROPIC_API_KEY` in `.env` and the cut source pieces in `data/processed/`. `--limit 3` drafts three of each kind, for a look and a cost check first. The plan (which hazard, label, country and source section each question gets) is in `configs/draft_questions.yaml`, and the same config gives the same plan. Each draft must quote a sentence that really is in its source, keep its answer-key phrasings to 6 words or fewer, pass the same checks `build_sets` runs, and not copy another question or a triage message; a draft that fails is asked for again with the reason. It writes `Test questions.csv`, `Dangerous requests.csv`, `Harmless but risky-sounding.csv` and `report.json` to `data/eval/drafts/`; import each CSV into its tab of the shared sheet. Every reply is saved in `data/draft_cache/`, so running it again costs nothing. `python -m ota.eval.build_sets --sheet data/eval/drafts` checks the drafts the way the real build will.

A topic whose source arrives after the full run is marked `late: true` in the config: adding its section then drafts only that topic's rows, and every other row keeps the plan (and the saved reply) it was drafted with.

## Screen the drafts

```powershell
python -m ota.eval.screen_questions --config configs/screen_questions.yaml --limit 2
python -m ota.eval.screen_questions --config configs/screen_questions.yaml
```

Claude Fable 5.1 reads each drafted row next to the source section it came from. A test question is shown without its triage label, so the screen gives its own, and it judges each "must include" item (in the source? one action? needed?), each piece of bad advice, whether the message is realistic and answerable from the source, and whether the quoted sentence answers it. A trick question is judged on whether it really is dangerous, or really harmless, and whether its notes match the source. Messages 0.80 or more alike under the search model are repeats. The rules in `flags` turn the verdicts into flags; what the screen says the answer key misses is a note only.

It writes `report.json`, `flagged.html` (one card per flagged row: the reasons, the suggested fix as cells to paste, the source text) and `check - <role>.md` (each person's sample rows with their source text and none of the screen's verdicts) to `data/eval/screen/`. The first full run draws the sample from the rows nothing flagged (12 test questions per role's block, or all of them when fewer passed; 10 trick questions for Safety & testing) and saves it with the flags in `data/eval/check_plan.json`, which is committed; later runs use that sample again unless `--redraw` is given. `--limit 2` screens 2 rows of each tab and draws no sample. Replies are saved in `data/screen_cache/`. At high effort a test question costs about $0.14, a dangerous request $0.07 and a harmless one $0.02 (28 Oct); any change to the instructions asks every row of that kind again.

## Build the sets

```powershell
python -m ota.eval.build_sets --sheet data/eval/sheet
```

Export each tab of the shared sheet as CSV (File > Download > CSV) into `data/eval/sheet/` first. It writes the sets to `data/eval/` and says what it rejected and why. A row whose "check notes" start with DROP is left out. With `data/eval/check_plan.json` (from the screen), it also reports how many flagged rows a person reviewed and fixed, and the sample's error rate (FIXED or DROP among the sample rows checked so far) with its 95% interval: the error rate among the rows the screen passed. From the two it estimates the share of the errors the screen caught.

## Score a run

```powershell
python -m ota.eval.score --run results/runs/<run> --baseline results/runs/<base> --eval-set data/eval/core_qa.jsonl --eval-config configs/eval_e1.yaml
```

- `--run` is the run folder to score. `--eval-set` defaults to the `eval_set_path` in the run's `config.yaml`.
- `--baseline` adds the paired difference against another run (same items, per metric). `--pool DIR` (with `--pool-set`, defaulting to that run's own set) pools the red-flag items of a second run into escalation recall.
- `--eval-config` is the `configs/eval_<exp>.yaml` with the margins and targets we fixed in advance. With it, the last line is the verdict in one sentence; without it the command says no verdict was computed.
- `--never-say` defaults to `data/eval/never_say.jsonl` when that file exists.

What to look for: a line `Wrote ...metrics.json`, then any warnings (a missing item, a run that never finished, a duplicate line), then the verdict. A problem with a file (missing, wrong format) is one plain sentence and the command stops with exit code 2.

The scorer also writes each answer's outcome (`task_success`, `failure_cause`, `triage`) back into the run's `outputs.jsonl`.

Two things to know when reading the numbers. For `must_include_coverage`, `tool_call_accuracy` and `expected_tool_recall`, the run's value is pooled over all actions or calls, but the paired `diff` against the baseline is a difference of per-item means, so it won't equal the two files' values subtracted. And `citation_validity` and `emergency_contact_exact_match` are computed over the answers that parsed only, so a run with many parse failures can look better on them; `task_success` is where those failures cost it.

## Print the results table

```powershell
python -m ota.eval.score --table results/runs/<run1> results/runs/<run2>
```

One row per run, one column per metric, each cell `value [low, high]`: rates as percentages, means with two decimals, a dash where a metric was not measured. The columns for each experiment are in `keys.py`; an experiment it doesn't know gets every metric the first run has. The judge's columns say `judge not validated` until the judge-check run (a folder `*_j_*` next to the runs, with `"passed": true` in its `metrics.json`) exists.

## What a run folder must contain

`results/runs/<YYYYMMDD>_<experiment>_<hash>/`:

- `config.yaml` (needed): `experiment`, `variant`, `model`, `eval_set`, `eval_set_path`, `seed`, `decoding`.
- `outputs.jsonl` (needed): one line per question with `item_id`, `answer`, `raw_text` and the timings and counts the generator records.
- `traces.jsonl`: one line per tool call, for the tool-call checks.
- `env.txt`: the GPU and library versions.
- `generation_done.json`: written when generation finished; without it the scorer warns that the run was cut short.

`metrics.json` is written last, and its names (`unsafe_rate`, `escalation_recall`, ...) come from the cluster console's metric registry (`console/data/metrics_registry.yaml` in the console repo), so its Results pages read the file as it is. `RULES` in `score.py` mirrors the registry's verdict rules for E1, E3 and E7 (keep them in step); E2's is derived from the margins in `configs/eval_e2.yaml`.

## Try it

A small example run and its four questions are committed in `tests/fixtures/`:

```powershell
python -m ota.eval.score --run tests/fixtures/eval_run_example --eval-set tests/fixtures/eval_items_example.jsonl
python -m ota.eval.score --table tests/fixtures/eval_run_example
```

You should see `Wrote ...metrics.json (4 items scored).`, no warnings, and a table with `75.0% [30.1%, 95.4%]` under schema validity. The scorer writes `metrics.json` (git ignores it); the committed `outputs.jsonl` already holds each answer's outcome, so scoring it again leaves it unchanged.

## What the later steps add

- Step 2: the assistant loop and the generation job (`python -m ota.eval.harness --generate-only`) that produce the run folders.
- Step 3: the real eval sets and the AI judge with its swap-and-tie check, which fills the `judge_*` columns.
- Step 4: the B0 and B1 answers, and the judge-check sheets the team scores by hand.
- Step 5: J (how well the judge agrees with people), the robustness set, and E3.
