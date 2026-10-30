# Contributions log

The course asks each of us to document the other three members' contributions (course pack §4). This log is the evidence: one line per piece of work, added when it happens, with where to find it. On Thu 12 Nov, write your statement about the other three from these rows.

How to add a line: date, your name, what you did in one sentence, and the link or place (pull request, commit, sheet tab, Drive file). Daily one-liners in the group chat are the reminder; this file is the record.

| Date | Who | What | Where |
|---|---|---|---|
| 23 Oct | Joshua | Repo layout, shared formats, data and model card skeletons, README | commit 90de8e4 |
| 23 Oct | Joshua | Training logger that draws the curves in the cluster console | commit 887570e |
| 23 Oct | Joshua | Downloaded and checked the sources: IFRC 2025, ATP 3-50.21, Nepal 2019, WHO SEARO 2016 | Drive `sources` |
| 24 Oct | Joshua | SFT training job with resume after a cluster pause; smoke run on the cluster; exact base-model commit in `env.txt` | commits 61aa456, e41edaf; run `20261024_smoke_0511e9` |
| 24 Oct | Joshua | Teacher wrapper for Groq; 480 triage drafts for the sheet | commit f9caf94; sheet tab "triage" |
| 24 Oct | Joshua | Tool list and system prompt; SFT data generator and a 6-piece pilot | commit e84654a |
| 24 Oct | Joshua | Architecture diagram, team plan, shared sheet, Drive folder and subfolders | Drive folder |
| 24 Oct | Joshua | Trip-details line, planned triage mix, review sample and sources kept out of training in the generator; eval configs with margins fixed in advance; project, debug and contributions logs; data and model cards | commit b20bd98 |
| 24 Oct | Joshua | Search starter code: `data/sources.yaml`, the chunker (clean text, sections, pieces in Qwen3 tokens) and meaning search with a saved index; the four sources cut into pieces | `src/ota/retrieval/`, Drive `sources/processed` |
| 24 Oct | Joshua | Tools starter code: `run_tool` with argument checks, `emergency_contacts` (numbers re-checked, sources linked) and `search_manuals`; five stubs with reference tests | `src/ota/tools/`, `tests/test_tools.py` |
| 24 Oct | Joshua | App starter code: the Streamlit screen, the answer and card rendering, the stand-in assistant with IFRC's steps for the demo scenarios | `src/ota/app/` |
| 24 Oct | Joshua | Source PDFs in Drive renamed by data-card ID; READMEs with each teammate's tasks in their folder | Drive `sources`; `src/ota/*/README.md` |
| 25 Oct | Joshua | Eval harness design: generation on the cluster and scoring on the laptop, the sets from the sheet, the judge and protocol J, E4, robustness, the E6 and E7 switches; decisions fixed in the eval configs and the project log | `docs/EVAL_HARNESS_DESIGN.md`; `configs/eval_e6.yaml`, `eval_e7.yaml`, `eval_j.yaml` |
| 25 Oct | Joshua | Eval harness, step 1: statistics with 95% intervals and paired differences, the per-answer checks and failure causes, the eval sets built from the sheet's CSV exports (with the answer sentences located in the source text), the scorer that writes `metrics.json` in the console's format with the pre-registered verdict, the results table; 112 new tests | `src/ota/eval/`, `src/ota/guardrails/unsafe.py`, `tests/test_{stats,sets,checks,build_sets,score,unsafe}.py` |
| 26 Oct | Joshua | Test questions: the precision each set size buys worked out; moved to drafting by script with every row checked by a member, at 120, plus the 45 trick questions; the judge fixed; team plan rewritten for checking instead of writing, with the example row in the short `\|` phrasings the scorer matches | team plan (Drive), `docs/PROJECT_LOG.md` row 46 |
| 26 Oct | Joshua | The question drafter: plans the 120 test questions and the 45 trick questions from the config, drafts each from a source section with Claude Opus 5.5, checks every draft (quote in the source, short phrasings, the builder's own checks, no copies of other questions or triage messages) and asks again with the reason; `build_sets` now skips DROP rows, counts the second checks with their interval and marks drafted rows; 27 new tests; a 3-of-each trial for $0.35 | `src/ota/eval/draft_questions.py`, `configs/draft_questions.yaml`, `src/ota/eval/build_sets.py`, `tests/test_draft_questions.py` |
| 28 Oct | Joshua | Reviewed Xavier's S1 pull request: licences and DOIs checked against their sources, changes requested (the missing `sources.yaml`, a wrong DOI, the Japan MOE credit lines) | PR #6 |
| 30 Oct | Darren | Eight emergency cards in the Appendix B3 layout, word for word from IFRC 2025, with the source named on each card; 51 tests; wired into the app | `src/ota/guardrails/cards.py`, `tests/test_cards.py` |
| 28 Oct | Joshua | SFT data before the full run: the teacher through OpenRouter's Groq route while Groq's paid plan can't be bought; 4 requests at a time; user messages too close to a test or triage message left out; trip details as the app sends them (places from its place picker, the date and time); `--limit` takes pieces from each source in turn; Xavier's 22-source pieces in; two 14-piece trials ($0.04), the first of which caught the teacher copying the trip-details line; 31 new tests | `src/ota/training/{teacher,make_sft_data}.py`, `configs/sft_data.yaml`, `tests/test_{teacher,make_sft_data}.py`, project log rows 49 to 53 |
