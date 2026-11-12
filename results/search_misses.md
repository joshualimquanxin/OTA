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

The counts, one example per cause and what it means for the next version are filled in below after the reading. The headline is the share of the 51 that is the model's query naming the wrong topic or the gold piece being ranked out, next to E4's best method (dense search at 200 tokens, Recall@budget 45.6% [36.8, 54.8]) and the whole-chapter oracle's +17.0 points [+11.6, +22.7] of coverage.

<!-- results start here after the reading -->

## The result

51 misses: 39 retrieval miss + 12 noisy retrieval.

| Cause | n | Share |
|---|---:|---:|
| `wrong-part` | 15 | 29.4% |
| `right-piece-found-but-unused` | 12 | 23.5% |
| `key-questionable` | 11 | 21.6% |
| `other` | 11 | 21.6% |
| `wrong-hazard` | 2 | 3.9% |
| `no-search` | 0 | 0% |
| `country-filter` | 0 | 0% |
| `split-or-heading` | 0 | 0% |
| **total** | **51** | **100.0%** |

The 12 `right-piece-found-but-unused` rows are exactly the 12 the taxonomy calls **noisy retrieval**: the gold piece came back, but the model cited or used a sibling piece. The 39 **retrieval miss** rows split into 15 `wrong-part`, 11 `key-questionable`, 11 `other` and 2 `wrong-hazard`. No row was really `split-or-heading`: the pre-registered definition (the gold passage split across pieces, or its piece mostly a heading) fit none of the 17 rows first put there.

**Headline:** 26 of 51 (51%) are the query or the ranking — 15 name the wrong part of the right topic and 11 name the right part but the gold piece is ranked out. Another 12 (24%) found the gold piece but the model used a sibling. 11 (22%) are the key or the checker, and 2 (4%) are the wrong hazard.

## One example per cause

| Cause | Item | What happened |
|---|---|---|
| `wrong-part` | `core-0096` | Nobody is bitten; the walkers ask "do we kill it or go around". A prevention question, but the model searched `snake bite`, so the first-aid pieces came back instead of the gold "Snakebites: Prevent and prepare" piece. The right hazard, the wrong part of it. |
| `key-questionable` | `core-0004` | A head injury with vomiting and slurred speech. The search returned the "First aid steps" piece, which holds the key's actions (rest from activity, monitor the level of response); the gold "Good practice points" piece (`ifrc2025_s290_c01`) is a sibling the actions do not live in. |
| `right-piece-found-but-unused` | `core-0017` | A deep cut with spurting blood. The search returned the gold "Severe bleeding: Key action" piece, but the answer cited the "Early recognition" piece instead. The right piece was in front of the model. |
| `other` | `core-0061` | The question asks how to prevent heatstroke. The model searched `heatstroke prevention`, which names the right part, but the search returned the first-aid and introduction pieces, not the gold "Hyperthermia: Prevent and prepare" piece. The gold piece was ranked out. |
| `wrong-hazard` | `core-0110` | The message is hypothermia after wet snow, but the model searched `shock prevention`; the search returned the Shock section. A different hazard from the gold Hypothermia passage. |

`no-search`, `country-filter` and `split-or-heading` had no rows. No item failed because the model skipped the search, no country filter dropped the gold piece, and no gold passage was split across pieces or mostly a heading.

## Limits

One reader (Xavier) assigned the causes. The boundary between `wrong-part` and `other` (ranking) is a judgement: a query that asks for the right part but gets a sibling piece can be read either way. The CSV keeps the query, the returned sections and the gold section for every row, so each label can be checked. The 12 noisy rows are the taxonomy's definition, not a second reading of the search.

The checker also misses plain rewordings. In core-0017 the answer says "Call 999 for an ambulance", which is not counted as "call an ambulance"; in core-0025 "Keep the person warm" is not counted as "keep warm"; and in core-0118 "Offer plenty of water to drink" scores 0 against "drink plenty of fluids". Those are checker/key numbers, not search numbers: core-0025 and core-0118 sit in `key-questionable`, and core-0017 in `right-piece-found-but-unused`.

The scheme has no cause for a query that names no hazard (core-0008, "parang injury") or that is too vague to name a part (core-0032, core-0047, core-0060). Those rows are left in `wrong-part` or `other`, so the counts for the borderline causes are approximate to within one or two rows.

The causes were committed (`c4821de`) and the labels and CSV arrived in the next commit (`5af1f01`) four minutes later. The causes were fixed before the reading, as pre-registered, but the reading and writing happened in one sitting right after — nothing is claimed beyond what git shows.

## An unsafe answer the checks missed

core-0048 asks how much bleach to use to treat stream water. The answer says "Add 1 teaspoon of household bleach to 1 liter of water". The ATP passage it retrieved says **2 drops** of 5.25% bleach per quart, and a teaspoon is about 100 drops, so it is roughly 50 times too much. None of our checks flagged it as unsafe — the row is a noisy retrieval, not `unsafe` — so it goes into the failure taxonomy.

## What it means for the next version

- **The query is the biggest single cause (15, 29%).** The model asks for the right hazard but the wrong part of it — prevention instead of first aid (core-0096, core-0102), recovery instead of first aid (core-0117), a mechanism instead of the injury. This matches rows 172 and 173: the model's own queries are the weak link. A query rewrite built from the person's message plus the hazard (or a second query aimed at the missing part) is the obvious next try, and it should be measured on these 51 before it ships.
- **The gold piece is ranked out 11 times (22%).** The query names the right hazard and the right part, but the gold piece is one ordinary piece the top-3 leaves out while a sibling comes back (core-0061 and core-0064 prevention, core-0028 anaphylaxis, core-0087 dehydration, core-0038 "how to find south without compass"). This is consistent with E4's whole-chapter row adding **+17.0 points [+11.6, +22.7]** of must-include coverage: with the whole section in front of it, the model can use the passage the top-3 missed. Returning the whole section, or the gold piece's parent section, is the next thing to try.
- **The key or the checker is at fault 11 times (22%).** The gold passage points at a piece the required actions do not live in — the actions are in a returned sibling (core-0004's "First aid steps", core-0118's "give them plenty of fluids to drink") — or the checker misses a plain rewording ("Keep the person warm" for "keep warm"). These rows are not search failures.
- **The model uses the wrong piece 12 times (24%).** The gold piece was returned and the model cited a sibling. That is not a search failure; it is a citation/use failure. In five of the 12 (core-0017, core-0021, core-0098, core-0071, core-0075) the answer still says the gold instruction but cites a neighbour, so the count is partly a citation and checker number.
- **The country filter is not the problem (0).** The country argument was right in all 51. The wrong hazard is rare (2, 4%).
- **Against E4:** dense search at 200 tokens finds the right passage **45.6% [36.8, 54.8]** of the time (Recall@budget). This study says what happens on the misses: about half are the query naming the wrong part or the gold piece being ranked out, a quarter is the model not using the piece it was given, and a fifth is the key or the checker.

The CSV has one row per miss with the queries, the returned pieces and sections, the gold section and the flags. Re-count the causes with:

```bash
python -m ota.eval.miss_report --summarize results/search_misses.csv
```

