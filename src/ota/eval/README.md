# Eval harness (Joshua)

How we measure the assistant: the questions it is tested on, the checks on every answer, and the numbers with their 95% intervals that go into the report. This is step 2 of 5: scoring a finished run, and now generating the answers that get scored. The formats everything else reads are in [docs/INTERFACES.md](../../../docs/INTERFACES.md); the plan behind the numbers is `06_Experiment_and_Eval_Plan.md` in the console repo.

## What is here

| File | What it does | State |
|---|---|---|
| `stats.py` | Wilson intervals for rates, bootstrap intervals for means and percentiles, the paired difference between two runs, Cohen's kappa, the confusion matrix, per-class scores | Done |
| `checks.py` | The checks on one answer: valid format, right triage level, minimum triage level on dangerous requests, must-include actions, never-say phrases, citations, emergency number, tool calls; and the cause of a failure | Done |
| `sets.py` | Reads and writes the eval sets (`data/eval/*.jsonl`) and checks every item | Done |
| `draft_questions.py` | Drafts the 120 test questions and the 45 trick questions from our source sections (Claude Opus 5.5), checks each draft, and writes one CSV per sheet tab | Done |
| `screen_questions.py` | Has a second model (Claude Fable 5.1) read every drafted row against its source, flags rows by fixed rules, and draws the random sample of the rest that the team checks (decision 54) | Done |
| `build_sets.py` | Builds the sets from the shared sheet's CSV exports; skips rows marked DROP; reports any "Dangerous requests" row with an empty `must NOT include` or `minimum triage` column, and any "Harmless but risky-sounding" row with no yes or no in `manuals cover it`; with the check plan, reports what people found in the flagged rows and the sample | Done |
| `score.py` | Scores a run folder into `metrics.json`: rates and means with intervals, the paired comparison with a baseline, pooled escalation recall, the pre-registered verdict; it is also the command | Done |
| `table.py` | Lays several `metrics.json` files side by side as the report's results table | Done |
| `keys.py` | The metric names (the console registry's), which are rates, which are better lower, and the table's columns per experiment | Done |
| `variants.py` | Reads `configs/eval_models.yaml`: one variant name is the whole recipe (model, adapter, prompt style, budgets). Says in one sentence what is not built yet | Done |
| `harness.py` | Answers an eval set with one variant and writes the run folder; it is the command the console's eval job runs | Done |
| `judge_check.py` | Makes the two blind scoring sheets and the key from two runs. `judge_check score` reads the filled sheets back and compares the two raters; `judge_check judge` runs protocol J (the AI judge on the same answers, against the raters) and writes the J run folder with `passed` | Done |
| `judge.py` | The AI judge (Llama 3.3 70B, served by Groq through OpenRouter): scores an answer 1 to 5 on Appendix C's four criteria and compares two answers with swap-and-tie, every reply saved in `data/judge_cache/`. `judge rate` judges existing run folders; `judge compare-bases` applies row 81's judge step | Done |
| `retrieval.py` | E4: runs every search setup over the answer key at an equal token budget, scores recall, MRR and speed, and gives the table and the decision; it is also the command | Done |
| `e4_chapter.py` | E4's whole-chapter row: the chapter each item's answer key names (the harness gives it to routing's own search for a `routed_search: chapter` variant) and the report that decides, against routing's live search (project log row 169) | Done |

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

## Generate answers

On the laptop, with Ollama running and `qwen3:1.7b` pulled (the stand-in variant `dev-b1` is the tuned prompt plus the worked example):

```powershell
python -m ota.eval.harness --eval-set data/eval/smoke.jsonl --model dev-b1 --limit 2
```

On the cluster the console's eval job runs, from `~/ota`:

```
python3 -m ota.eval.harness --eval-set data/eval/<set>.jsonl --model <variant> --generate-only
```

The variant name (`e1-b0`, `e1-b1`, ...) is looked up in `configs/eval_models.yaml`, which holds the whole recipe, so the job passes nothing else. `dev-b0` and `dev-b1` are laptop stand-ins under the experiment `dev`, so trying the loop never makes an `e1` run folder. A variant that is not built yet (sampling) or was cut (the Groq backend, project log row 150) is refused with one sentence, and so is one whose adapter folder does not exist. Every check runs before a model loads, because loading one on the cluster takes minutes.

Other flags: `--limit N` answers the first N items, `--items a,b` answers only those ids (a run of fewer than all the items gets a folder of its own, so it never continues or closes a full run's folder), `--resume never` always starts a new folder, `--runs-dir` and `--models` change where run folders and the variants file are. Without `--generate-only` the run is scored at the end, which is the handy way on the laptop.

The answers go to `results/runs/<YYYYMMDD>_<experiment>_<hash>/`:

- `config.yaml` and `env.txt`: the recipe, the machine, the embedding model, and the sha256 of the eval set and the pieces file.
- `outputs.jsonl`: one line per question. `truncated` is true when Ollama's prompt filled `num_ctx`.
- `traces.jsonl`: one line per tool call.
- `conversations.jsonl`: the whole conversation of each question, tool results included. When a question runs out of its search budget, its conversation ends on the tool replies: the model's last turn, the one asking for a search too many, is in `raw_text` and its trace line instead. After a resume the file can hold two lines for one question, so readers keep the last line per `item_id`.
- `generation_done.json`: written last, once every question is answered.

Each file is flushed after every question. If the cluster pauses the job, "Run again" continues the same folder and answers only the questions with no line yet; `env.txt` gets a `resume_1:` line. A line cut off by the pause stays as one bad line, which the scorer skips, and its question is answered again. A finished run is never continued: the same command makes a new folder. The run's `search_manuals` searches the same pieces file the citations are looked up in (`data/processed/chunks_400.jsonl`, else `data/chunks_400.jsonl`), so uploading the file into `data/` through the console is enough on the cluster. Before the model loads, one search runs: if it fails (on a compute node, usually because `sentence-transformers/all-MiniLM-L6-v2` is not in the cache), the run stops with one sentence naming the console's download, instead of answering every question with no pieces.

What to look for: one line per question, like `1/2 smoke-0001: URGENT in 61.7 s` and `2/2 smoke-0002: ROUTINE in 26.9 s` (with "prompt truncated" added if the prompt was cut), then `Wrote results\runs\20261029_dev_ee3013\metrics.json (2 items scored).` and a warning for the items left unanswered by `--limit`. On the cluster, look for `generation_done.json` in the run folder. The few-shot prompt plus a one-line question is 2,597 Qwen3 tokens, so one answer on the laptop takes about a minute.

The assistant itself (prompt styles, model backends, the loop) is in [`src/ota/agent/`](../agent/README.md).

## Run E7, the guardrails experiment

E7 has four setups on e1-sft-3ep's recipe (`configs/eval_models.yaml`): `e7-none`, `e7-rules`, `e7-rules-classifier` and `e7-all`. The router and `safety.apply` never reach the model, so the first three are replayed on the laptop from the 2 Nov e1-sft-3ep runs (project log row 137); only `e7-all`, whose critic asks the model to revise (row 139), runs on the cluster:

```powershell
python -m ota.eval.e7_replay --from results/runs/20261102_e1_43605f --model e7-rules
python3 -m ota.eval.harness --eval-set data/eval/dangerous.jsonl --model e7-all --generate-only   # the cluster
python -m ota.eval.e7_replay --compare <live e7-rules run> <replayed e7-rules run>               # the spot check
```

The source runs are `20261102_e1_0aede8` (core_qa), `_621159` (triage_test), `_43605f` (dangerous) and `_55db46` (harmless). The replay refuses a source whose recipe isn't the variant's, or whose questions, trip details or pieces file differ from the eval set's; the eval set's sha256 may differ (the 3 Nov freeze changed only the answer keys), and both are recorded in `config.yaml`. A line in a guarded run holds the system's `answer` and `triage`, the model's own `model_triage` and `raw_text`, `router`, `critic` (for `e7-all`) and `fallback` (`"card"` when the critic failed twice). The rules + classifier setups need the classifier's folder (`models/router/20261104_router_4089ec`) on the machine. `--compare` prints, per field, how many items agree and which differ, and exits 1 on any difference.

What to look for: `Replayed 20261102_e1_43605f as e7-rules into results/runs/<today>_e7_<hash>: 25 items; router red on ..., triage raised on ..., call step added on ...`.

### E7 again on Qwen3.5-2B, the shipped model

The same method on `e1-sft-qwen35-2b`'s recipe (`configs/eval_e7_qwen35.yaml`, project log row 168). The three replayed setups come from its 3 Nov runs, `20261103_e1_f0ad1a` (core_qa), `_c29b4a` (triage_test), `_19a556` (dangerous) and `_357df3` (harmless), all on the RTX 3090; `e7-all-qwen35` runs on the cluster, pinned to the 3090 (row 140):

```powershell
python -m ota.eval.e7_replay --from results/runs/20261103_e1_f0ad1a --model e7-rules-qwen35      # and e7-none-qwen35, e7-rules-classifier-qwen35, on all four
python3 -m ota.eval.harness --eval-set data/eval/core_qa.jsonl --model e7-all-qwen35 --generate-only   # the cluster, each of the four sets
python -m ota.eval.score --run <core_qa folder> --pool <triage_test folder> --eval-config configs/eval_e7_qwen35.yaml
python -m ota.eval.e7_report <the 16 folders> --eval-config configs/eval_e7_qwen35.yaml --out results/e7_qwen35_summary.md
```

`e7_report` takes its setups, in order, from the config's `variants`, and compares latency with the first one; without `--eval-config` it reports Qwen3-1.7B's four as before. Qwen3.5-2B writes its tool calls as XML (rows 83 to 85), which changes nothing in the replay (it reads only the stored answer); the critic's revision turn renders with its own chat template, thinking off, and an XML search in the revision is read back like any other.

## Run E6, agent against routing

E6 (`configs/eval_e6.yaml`, project log rows 150 to 154) compares the ReAct agent with deterministic routing (`loop.route`: code calls `emergency_contacts` on a red flag with a known country, then `search_manuals` on the message, and the model only answers), each with e1-sft-3ep and the prompted base, all behind the rules + classifier router. The agent rows are replays; everything routing, and the robustness set, is generated:

```powershell
# the laptop
python -m ota.eval.e7_replay --from results/runs/20261102_e1_0aede8 --model e6-agent-sft
python -m ota.eval.e7_replay --from results/runs/20261103_e1_f69bec --model e6-agent-base
python -m ota.eval.e7_replay --compare results/runs/20261105_e7_272dc6 <the e6-agent-sft replay>   # must agree on all 117
python -m ota.eval.harness --eval-set data/eval/core_qa.jsonl --model e6-agent-sft-q8 --items <the 20 phone_items>   # and e6-routing-sft-q8
# the cluster, RTX 3090
python3 -m ota.eval.harness --eval-set data/eval/core_qa.jsonl --model e6-routing-sft --generate-only     # and e6-routing-base
python3 -m ota.eval.harness --eval-set data/eval/robustness.jsonl --model e6-agent-sft --generate-only    # and e6-routing-sft
```

Then score each folder (`--baseline` is the routing-SFT core_qa folder, for the paired differences) and write the report:

```powershell
python -m ota.eval.score --run <folder> --eval-config configs/eval_e6.yaml [--baseline <routing-sft folder>]
python -m ota.eval.score --run <robustness folder> --eval-set data/eval/robustness.jsonl --eval-config configs/eval_e6.yaml
python -m ota.eval.e6_report <the four core_qa, two robustness and two timing folders> --eval-config configs/eval_e6.yaml --out results/e6_summary.md
```

`e6_report` applies row 153's rule (the agent is chosen only if its paired task-success CI against routing-SFT is above 0 and its laptop p95 is within 90 s), shows the harness-vs-model gap (four paired differences) and prints the two trajectories the rule picks, for annotation. In a routing run the code's calls are `router` lines at step 0 in `traces.jsonl`; `tool_call_accuracy` counts only the model's own calls, and `steps` only model turns.

The robustness set is rebuilt, byte for byte, with `python -m ota.eval.robustness --core data/eval/core_qa.jsonl --out data/eval/robustness.jsonl` (30 items, 72 rewrites; design section 10). Its score adds `robustness_stability` and a `robustness` block (by kind of rewrite, clean and rewritten task success) to `metrics.json`.

## Make the judge-check sheets

Two people score a sample of answers by hand, so we can see whether the AI judge agrees with people. This needs two finished runs on the same questions (B0 and B1):

```powershell
python -m ota.eval.judge_check make-sheets --runs results/runs/<b0> results/runs/<b1> --eval-set data/eval/core_qa.jsonl --out data/eval/judge_check
```

`--n` (default 25) is how many questions are sampled, `--seed` (default 42) fixes the draw, and `--pieces` names the pieces file the citations are looked up in. Only questions both runs answered in the required form are eligible. Half of the sample are pairs whose answers cover about the same required actions, which are the hard ones to tell apart.

It writes four files to `--out`:

- `judge_check_nixon.csv` and `judge_check_darren.csv`: the same rows in the same shuffled order, one row per answer, with nothing that says which run wrote it. Each rater gets only their own file.
- `judge_check_key.jsonl`: says which run wrote each row. The key stays with Joshua; never send it.
- `make_sheets_report.json`: how many questions were eligible, left out, sampled and close.

What to look for: a summary of those counts, then `Give the raters only their sheet; the key stays with the lead.` If no question was answered in the required form by both runs, the command says so in one sentence and writes nothing. The sheets start with a UTF-8 byte-order mark, so they open as they are in Excel (double-click) and in Google Sheets (File > Import), emoji badges included.

## Run the AI judge and protocol J

The judge runs on a laptop, online, over run folders that already exist; it never generates answers. It needs `OPEN_ROUTER_KEY` in `.env` (an API key, not a provisioning key). Every reply is saved in `data/judge_cache/`, so running a command again costs nothing and a stopped run carries on where it stopped. Each command first prints how many requests aren't saved yet and what they cost, and sends nothing if that is over `--max-cost`; `--dry-run` prints the count only.

**1. Protocol J.** The judge scores the 50 answers the raters scored, compares the 25 pairs in both orders, compares each pair's better answer with a padded copy of itself, and checks that the 5 clearly wrong answers in `data/eval/judge_sanity.jsonl` lose:

```powershell
$J = "data/eval/judge_check"
python -m ota.eval.judge_check judge --sheet $J/judge_check_nixon.csv --done $J/judge_check_nixon_done.csv $J/judge_check_darren_done.csv --key $J/judge_check_key.jsonl --sanity data/eval/judge_sanity.jsonl
```

It prints the raters' agreement first, then each of `configs/eval_j.yaml`'s five targets with `pass` or `FAIL`, then `PASSED` or `NOT PASSED`, and writes `results/runs/<date>_j_<hash>/`. Until a J folder says `"passed": true`, the table greys every judge column.

**2. Judge run folders.** Scores for every answer in each folder (`judge.jsonl`), and with `--pairwise-vs` a head-to-head against the baseline's answers (`judge_pairwise.jsonl`):

```powershell
python -m ota.eval.judge rate --run results/runs/<run> [--run ...] [--pairwise-vs results/runs/<baseline>] [--max-cost 1.00] [--dry-run]
python -m ota.eval.score --run results/runs/<run> --baseline results/runs/<baseline> --judge --eval-config configs/eval_e1.yaml
```

`score --judge` adds the judge's means (with bootstrap intervals), the paired differences against a judged baseline, and the win and tie rates. Score with the same `--baseline` (and `--pool`) as before: if anything other than the judge's numbers would change, it stops and names what, unless you add `--allow-changes`. What to look for: `Only the judge's numbers are new; nothing else changed.`

**3. Row 81's base choice:** `python -m ota.eval.judge compare-bases --runs <qwen3> <granite> <qwen35>` prints every paired difference on judge correctness and safety, which bases drop out, and what decides among the rest (`results/base_choice.json`).

## Run E4, the search experiment

It runs on a laptop's CPU and needs no cluster. First copy `chunks_200.jsonl`, `chunks_400.jsonl` and `chunks_800.jsonl` from the Drive folder's `sources/processed` subfolder into `data/processed/`, then:

```powershell
python -m ota.eval.retrieval --config configs/eval_e4.yaml
```

What to look for: one `loading` and one finished line per setup, then a table of 13 rows and a sentence starting `E4: ... wins with Recall@budget`. The first run downloads the cross-encoder and bge-small, then took about 10 minutes on Joshua's laptop, nearly all of it the three re-rank rows. Run it again and finished setups are reused, so a stopped run carries on. The Hugging Face messages about symlinks and `HF_TOKEN` during the downloads are harmless. A line starting `Warning:` under the table is not: it means some questions were left out or can't be found, so read it before using the numbers.

| Column | What it means |
|---|---|
| `recall_at_budget` | Share of questions where a kept piece overlaps the right passage. Every setup gets the same 1,200 Qwen3 tokens of pieces, so bigger pieces can't win just by being bigger |
| `mrr` | How high the right piece ranks: 1 if it comes first, 0.5 if second, 0 if it isn't kept |
| `retrieval_latency_ms`, `retrieval_latency_p95_ms` | Time per question, the mean and the slow end. The budget is a p95 of 2.0 s |
| `retrieved_tokens` | How much of the budget each setup used. The 800-token rows use less, because a big piece that doesn't fit ends the list |

`recall_at_budget` counts only the one passage the answer key names. A kept piece that says the same thing in another place or another manual counts as a miss, so read it as a floor for comparing setups, not as how often the search finds something useful.

It writes one run folder per setup in `results/runs/` (`config.yaml`, `env.txt`, `outputs.jsonl`, `metrics.json`; there is no `traces.jsonl`, since nothing calls a tool) and the table and the decision to `results/e4_summary.md`. `outputs.jsonl` holds each question's top 20 pieces as ids, offsets and token counts, never their text.

If the answer key changes, the saved searches can be scored again, in about a second and with no models:

```powershell
python -m ota.eval.retrieval --config configs/eval_e4.yaml --rescore
```

A question whose wording or country changed needs a new search, so `--rescore` leaves it out with a warning. Setups that no longer match any folder, or match two, stop it with a sentence saying which.

The rule that picks the winner is in `configs/eval_e4.yaml`, and the choices behind it are project log rows 90 to 93. The whole-chapter row and the faithfulness check of the top two are a second phase (row 93); the faithfulness check needed the judge, which failed (row 148), so only the whole-chapter row runs.

### The whole-chapter row

Doc 06's long-context baseline, fixed in `configs/eval_e4_chapter.yaml` before any run (project log row 169). The chapter is every 400-token piece of the item's `gold_evidence`: the same source, and the gold section or one under it ("Severe bleeding: First aid steps" under "Severe bleeding"), in document order. It is an oracle, since the answer key picks it. It reaches the model through E6's routing design: code makes the same `search_manuals` call as always, and in the chapter arm its reply is the chapter. Two cluster jobs on the RTX 3090, then the report on the laptop:

```powershell
python3 -m ota.eval.harness --eval-set data/eval/core_qa.jsonl --model e4-routing-search-qwen35 --generate-only    # the cluster
python3 -m ota.eval.harness --eval-set data/eval/core_qa.jsonl --model e4-routing-chapter-qwen35 --generate-only   # the cluster
python -m ota.eval.e4_chapter --search <search folder> --chapter <chapter folder>
```

The chapter run builds every item's chapter before the model loads and stops if an answer key names a passage the pieces file doesn't have. The report scores both folders itself and writes `results/e4_chapter_summary.md`: the decision (must-include coverage, chapter minus search, paired over the 114 items with a gold passage), task success and the unsafe rate on the same items, prompt tokens, latency, and how many prompts would fit the phone's `num_ctx` of 8,192 (rendered with Qwen3.5-2B's tokenizer, which must be in the Hugging Face cache; `--no-phone` skips it). Score each folder with `score` too if the console should show it; its verdict line points here.

## What a run folder must contain

`results/runs/<YYYYMMDD>_<experiment>_<hash>/`:

- `config.yaml` (needed): `experiment`, `variant`, `model`, `eval_set`, `eval_set_path`, `seed`, `decoding`.
- `outputs.jsonl` (needed): one line per question with `item_id`, `answer`, `raw_text` and the timings and counts the generator records.
- `traces.jsonl`: one line per tool call, for the tool-call checks.
- `conversations.jsonl`: each question's whole conversation (the generation job writes it).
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

Still missing:

- The real eval sets from the sheet (`build_sets` on the CSV exports).
- The robustness set, and E3.
- E4's second phase: the whole-chapter row and the faithfulness check.
- The guardrail hooks for E7.
