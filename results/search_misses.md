# Why search misses on `core_qa`

Run: `20261103_e1_f0ad1a` (e1-sft-qwen35-2b, `core_qa`, 117 items).
Eval set: `data/eval/core_qa.jsonl`. Pieces: `data/processed/chunks_400.jsonl`.
The 51 items are the ones the scorer recorded as **retrieval miss** (39) or **noisy retrieval** (12).

## Pre-registered causes

Written down and committed **before reading any of the 51 rows** (project log row 179). Each item gets one cause, the first that fits in this order, and a short note saying why.

| # | Cause | What it means |
|---|---|---|
| 1 | `no-search` | The model never called `search_manuals`, or every search call failed. |
| 2 | `wrong-hazard` | The query is about a different hazard than the gold section. |
| 3 | `wrong-part` | Right hazard, wrong part of it: prevention instead of first aid, recognition instead of treatment, or the reverse. |
| 4 | `country-filter` | The `country` argument, or its absence, filtered out the gold piece. |
| 5 | `split-or-heading` | The gold passage is split across pieces, or the piece that covers it is mostly a heading, so no returned piece contains the needed text. |
| 6 | `right-piece-found-but-unused` | A gold piece was returned, but the model cited or used other pieces. This is the taxonomy's "noisy retrieval": a model/citation problem, not a search problem. |
| 7 | `key-questionable` | The gold passage or the answer key is wrong or too strict, for example the checker misses a paraphrase or the required action is not in the gold passage. |
| 8 | `other` | None of the above; the note says what happened. |

The first six are the search's fault in the narrow sense (1 to 5) or the model's use of the search (6). The last two keep the study honest about the key and the unexpected.

## Method

`python -m ota.eval.miss_report --run results/runs/20261103_e1_f0ad1a` writes `results/search_misses.csv`: one row per miss, with the message, the model's search queries and what came back, the gold section, the sections of the returned pieces, and whether a gold piece was retrieved or cited. The rows are read one by one and given a cause and a note.

The counts, one example per cause and what it means for the next version are filled in below after the reading. The headline is the share of the 51 that is the model's query naming the wrong topic, next to E4's best method (dense search at 200 tokens, Recall@budget 45.6% [36.8, 54.8]) and the whole-chapter oracle's +17.0 points [+11.6, +22.7] of coverage.

<!-- results start here after the reading -->
