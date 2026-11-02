# Search (Xavier)

The library of trusted sources and the search that finds the right passage. Your tasks are S1 to S5 in the team plan; the formats everything else reads are in [docs/INTERFACES.md](../../../docs/INTERFACES.md).

## What is here

| File | What it does | State |
|---|---|---|
| [`../../../data/sources.yaml`](../../../data/sources.yaml) | The list of sources: file, pages to keep, how to find sections, country | Joshua's four sources are in. You add yours (S1) |
| `sources.py` | Reads that list and checks it | Done |
| `extract.py` | PDF pages to clean text: ligatures, bullets, running headers and footers, page numbers | Done |
| `sections.py` | Finds the sections ("Snakebites: First aid steps") from bookmarks, numbered headings or headings in capitals | Done |
| `chunk.py` | Cuts every source into pieces of 200, 400 and 800 tokens and writes the cleaned text | Done (S2 is running it) |
| `search.py` | `search(question, k, country)` over the pieces: the four methods E4 compares, plus `steps`, the dense search the assistant uses (project log row 100) | Done (S3) |

## S1: collect and log the sources (Mon 26 Oct)

1. Save each source as a PDF (Chrome: Ctrl+P, "Save as PDF", one file per page or chapter).
2. Name the file by its ID in [data/DATA_CARD.md](../../../data/DATA_CARD.md), e.g. `cdc_yb2026_altitude.pdf`, and put it in the Drive folder's `sources` subfolder. Joshua's four are already there under their IDs.
3. Add a row to the data card and an entry to `data/sources.yaml`. The entry needs `id`, `title` and `file`; add `country: NP` (or `MY`, `JP`) when the source is for one country, and `pages` when the file has front matter you don't want. `sections: none` always works; the file's comments explain the other choices.

## S2: cut the sources into pieces (Tue 27 Oct)

```powershell
# copy the Drive "sources" folder into data/raw/ first, or point --raw at it:
python -m ota.retrieval.chunk --raw "G:\My Drive\IS469 G2T1 OTA\sources"
python -m ota.retrieval.chunk --only cdc_yb2026_altitude     # one source while you try settings
```

It writes `data/processed/chunks_200.jsonl`, `chunks_400.jsonl`, `chunks_800.jsonl`, one `<id>.txt` per source and `report.json` (pages, sections, pieces, longest piece). Sizes are counted in our model's tokens (Qwen3; the tokenizer downloads once, about 10 MB).

Check the result with `report.json` and a look at the sections:

```powershell
python -c "import json; print(sorted({json.loads(l)['section'] for l in open('data/processed/chunks_400.jsonl', encoding='utf-8') if 'cdc_yb2026' in l}))"
```

Sections should read "Topic: Subsection". If a source comes out as one block or with odd section names, try another `sections:` setting or a `pages:` range; the WHO guideline is `none` for now because its numbered lists look like headings, and a better rule for it is welcome.

Then upload the three `chunks_*.jsonl` files and the `.txt` files to the Drive folder's `sources/processed` subfolder. They never go to GitHub (the sources' text isn't ours to publish).

Already done for the four sources that are in, 24 Oct: IFRC 2025 gives 690 pieces of 400 tokens from 657 sections, the army manual 176, Nepal 92, WHO 338.

## S3: the four search methods (Thu 29 Oct)

All four are implemented in `search.py`: dense meaning search, BM25 keyword search, hybrid search with reciprocal rank fusion, and cross-encoder re-ranking.

| Method | Where | Test that shows it works |
|---|---|---|
| keywords (BM25) | `Index.bm25_scores` | `test_bm25_ranks_the_piece_with_the_exact_words_first` |
| both merged (reciprocal rank fusion) | `Index.fused_ranks` | `test_fusion_adds_one_over_60_plus_rank_and_breaks_ties_by_index` (formula and ties) and `test_hybrid_search_merges_both_rankings` (the search path) |
| re-ranking with a cross-encoder | `Index.rerank_scores` | `test_reranking_scores_each_piece_against_the_question` |

The tests are in [tests/test_search.py](../../../tests/test_search.py). Run them with:

```powershell
pytest tests/test_search.py
python -m ota.retrieval.search "snake bit my ankle" --country MY --method bm25   # try it on the real pieces
```

`REAL_QUESTIONS` at the bottom of `tests/test_search.py` has five questions that each find the right section with both dense and hybrid search. Those tests use the real embedding model and pieces, so they skip until both are on the machine.

Mind this for E4's write-up: all-MiniLM reads only the first 256 word-pieces of a piece and the cross-encoder the first 512, so with 400- and 800-token pieces they see the start of each piece only.

## S4 and S5

S4 (Sat 31 Oct) is in the shared sheet: paste the sentence from the source that answers each test question into the "answer sentence" column; Joshua's script finds its position in the cleaned text. S5 (Mon 2 Nov) is the E4 command Joshua posts in the group chat on Sun 1 Nov; [the eval README](../eval/README.md#run-e4-the-search-experiment) says what it does and what to look for.

## Handing in

Code and `data/sources.yaml` by pull request (or send the files in the group chat); the data card too. Pieces, cleaned text and the index (`data/index/`) stay out of git.
