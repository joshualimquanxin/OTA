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

## The result

51 misses: 39 retrieval miss + 12 noisy retrieval.

| Cause | n | Share |
|---|---:|---:|
| `wrong-part` | 17 | 33% |
| `split-or-heading` | 17 | 33% |
| `right-piece-found-but-unused` | 12 | 24% |
| `other` | 3 | 6% |
| `wrong-hazard` | 2 | 4% |
| `no-search` | 0 | 0% |
| `country-filter` | 0 | 0% |
| `key-questionable` | 0 | 0% |
| **total** | **51** | **100%** |

The 12 `right-piece-found-but-unused` rows are exactly the 12 the taxonomy calls **noisy retrieval**: the gold piece came back, but the model cited or used a sibling piece. The 39 **retrieval miss** rows split into 17 `wrong-part`, 17 `split-or-heading`, 3 `other` and 2 `wrong-hazard`.

**Headline:** 34 of 51 (67%) are the query or the cut — 17 name the wrong part of the right topic and 17 are the right section with the gold passage in a different piece. Another 12 (24%) found the gold piece but the model used another one. Only 2 (4%) are the wrong hazard.

## One example per cause

| Cause | Item | What happened |
|---|---|---|
| `wrong-part` | `core-0061` | The question asks how to prevent heatstroke on the Kumano Kodo. The model searched `heatstroke prevention`, but the search returned the first-aid and introduction pieces, not the gold "Hyperthermia: Prevent and prepare" piece. The right hazard, the wrong part of it. |
| `split-or-heading` | `core-0004` | A head injury with vomiting and slurred speech. The search returned four pieces from the right section, but the gold piece (`ifrc2025_s290_c01`) was not one of them; the answer used the severe-head-injury piece. The section was found; the passage was in a sibling piece. |
| `right-piece-found-but-unused` | `core-0017` | A deep cut with spurting blood. The search returned the gold "Severe bleeding: Key action" piece, but the answer cited the "Early recognition" piece instead. The right piece was in front of the model. |
| `wrong-hazard` | `core-0110` | The message is hypothermia after wet snow, but the model searched `shock prevention`; the search returned the Shock section. A different hazard from the gold Hypothermia passage. |
| `other` | `core-0062` | Heat exhaustion. The query is on topic, but the search returned CDC and WMS heat pieces and not the gold IFRC Hyperthermia piece. The answer may be substantively right; the ranking chose other sources. |

`no-search`, `country-filter` and `key-questionable` had no rows. No item failed because the model skipped the search, no country filter dropped the gold piece, and the key was not the explanation for any of the 51.

## Limits

One reader (Xavier) assigned the causes. The boundary between `wrong-part` and `split-or-heading` is a judgement: a query that asks for the right part but gets a sibling piece can be read either way. The CSV keeps the query, the returned sections and the gold section for every row, so each label can be checked. The 12 noisy rows are the taxonomy's definition, not a second reading of the search.

## What it means for the next version

- **The query is the biggest single cause (17, 33%).** The model asks for the right hazard but the wrong part of it — prevention instead of first aid, a mechanism instead of the injury, a compass instead of dead reckoning. This matches rows 172 and 173: the model's own queries are the weak link. A query rewrite built from the person's message plus the hazard (or a second query aimed at the missing part) is the obvious next try, and it should be measured on these 51 before it ships.
- **The cut is the other third (17, 33%).** The right section is found, but the gold passage is in a different piece: the answer is split across pieces or the gold piece is mostly a heading. This is exactly why E4's whole-chapter row adds **+17.0 points [+11.6, +22.7]** of must-include coverage: with the whole section in front of it, the model can use the passage the search's top-3 missed. Smaller pieces or a parent-child return (the section, not the piece) are the next thing to try.
- **The model uses the wrong piece 12 times (24%).** The gold piece was returned and the model cited a sibling. That is not a search failure; it is a citation/use failure. A citation check that prefers the returned gold, or a prompt that asks the model to use the retrieved passage it cites, would address it. The noisy-retrieval count is a model number as much as a search number.
- **The country filter is not the problem (0).** The country argument was right in all 51. The key is not the problem either (0 `key-questionable`), though the 3 `other` rows are a source-ranking issue: the right topic, but CDC/WMS came back instead of the gold IFRC piece.
- **Against E4:** dense search at 200 tokens finds the right passage **45.6% [36.8, 54.8]** of the time (Recall@budget). This study says what happens on the misses: two thirds are the query naming the wrong part or the passage being in a sibling piece, and one quarter is the model not using the piece it was given.

The CSV has one row per miss with the queries, the returned pieces and sections, the gold section and the flags. Re-count the causes with:

```bash
python -m ota.eval.miss_report --summarize results/search_misses.csv
```

