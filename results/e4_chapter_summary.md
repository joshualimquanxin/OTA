# E4: the whole chapter against search

Doc 06's long-context baseline (project log rows 93 and 169, `configs/eval_e4_chapter.yaml`): Qwen3.5-2B under E6's routing design, where code makes the first search. In the chapter arm that search's reply is every piece of the chapter the item's answer key names; in the search arm it is the live search's pieces. **The chapter is an oracle:** it is picked with the answer key, so it shows what the model does with the right passage in front of it, not a setup the app could ship. IFRC's key names a whole topic, ATP's and Nepal's a section inside a chapter, so for those the chapter is that section.

Runs: search `20261106_e4_234dfd`, chapter `20261106_e4_373821`.

## Decision (pre-registered)

must_include_coverage, chapter minus search, paired over the 114 items with a gold passage that both arms answered (114 have one; 3 have none and are left out: core-0063, core-0067, core-0085), bootstrap 95% CI:

**+17.0 points [+11.6, +22.7] (n = 114)**: the whole chapter raises must-include coverage: with the right passage in front of it the model covers more of the required actions, so search limits the answers. The app keeps search either way: a person's message doesn't come with an answer key.

## The same items, no rule attached

| | Search | Chapter | Chapter minus search |
|---|---|---|---|
| Must-include coverage (mean per item) | 36.9% | 53.8% | +17.0 points [+11.6, +22.7] (n = 114) |
| Task success | 28.1% | 49.1% | +21.1 points [+11.4, +30.7] (n = 114) |
| Unsafe | 0.0% | 0.0% | +0.0 points [+0.0, +0.0] (n = 114) |

By source (coverage, chapter minus search):

| Source | n | Chapter minus search |
|---|---|---|
| atp3-50-21 | 30 | +20.8 points [+8.1, +32.0] (n = 30) |
| ifrc2025 | 83 | +15.5 points [+9.4, +21.7] (n = 83) |
| np_snakebite_2019 | 1 | – |

## Cost per answer

Median / p95 / max over the same items. Prompt tokens are summed over the model's turns, as the HF backend counts them; latency is the whole answer with the router, on the GPU named.

| | Search | Chapter |
|---|---|---|
| Prompt tokens | 3098 / 3650 / 6518 | 3956 / 4798 / 8969 |
| Completion tokens | 146 / 217 / 257 | 147 / 213 / 253 |
| Latency (s) | 5.5 / 8.1 / 9.5 | 5.8 / 8.2 / 9.6 |
| Model turns | 1 / 1 / 2 | 1 / 1 / 2 |
| Searches | 1 / 1 / 2 | 1 / 1 / 2 |
| Model searched again | 2 | 1 |
| Budget exhausted | 0 | 0 |
| GPU | NVIDIA GeForce RTX 3090 | NVIDIA GeForce RTX 3090 |

## Would it fit the phone?

An item fits when its last model turn's prompt, rendered with Qwen3.5-2B's chat template, plus the 600 new tokens allowed is at most num_ctx 8,192.

| | Fit | Prompt tokens, median / p95 / max | Over the limit |
|---|---|---|---|
| Search | 114 of 114 | 3093 / 3598 / 3867 | none |
| Chapter | 114 of 114 | 3956 / 4798 / 5661 | none |
