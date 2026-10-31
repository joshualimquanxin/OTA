# Shared formats

**Draft until Mon 26 Oct, 11:59 pm,** when Nixon confirms the tools (T1). After that, a change needs all four of us to agree in the group chat, because other people's code reads these.

## Cleaned source text (`data/processed/<source_id>.txt`)

One text file per source: the PDF's text after cleaning (ligatures fixed, page headers and footers removed, the sections we don't use dropped). Every `char_start` and `char_end` below is a position in this file, so the search answer key (S4) and the pieces agree whatever the piece size. The chunker (`python -m ota.retrieval.chunk`, sources and their settings in `data/sources.yaml`) writes these files next to the pieces, with a `report.json` of the counts. Pieces and cleaned text go to the Drive folder's `sources/processed` subfolder, not to GitHub: the sources' text isn't ours to publish.

## Search piece (`data/processed/chunks_<size>.jsonl`, one per line)

```json
{"chunk_id": "ifrc2025_s05_c03", "source_id": "ifrc2025",
 "title": "International First Aid, Resuscitation and Education Guidelines 2025",
 "section": "Snakebites: First aid steps",
 "char_start": 18240, "char_end": 19910, "country": null, "text": "…"}
```

- `section` is written "Topic: Subsection" (the heading path, with a colon after the topic). The training-data generator reads the text before the colon to keep decoy pieces off the gold piece's topic.
- `source_id` is the ID column of `data/DATA_CARD.md`. Pieces whose `source_id` starts with `wms`, `who`, `my_snakebite` or `np_snakebite` are searched at answer time but never used to make training data (their licences don't allow it, or state none).
- `country` is `null` for a source that applies anywhere. A source written for one country gets its two-letter code: Nepal's snakebite guideline is `"NP"` and Malaysia's `"MY"`, because their advice fits that country's snakes and may be wrong elsewhere.

## Search result (what `search(question, k, country=None)` returns, one per piece)

```json
{"chunk_id": "…", "source_id": "…", "title": "…", "section": "…",
 "char_start": 18240, "char_end": 19910, "country": null, "text": "…",
 "scores": {"bm25": 12.3, "dense": 0.71, "rrf_rank": 2, "rerank": 0.93}}
```

With `country` given, search looks through the pieces that apply anywhere plus that country's own. Without it, only the pieces that apply anywhere. A search method that doesn't produce a score leaves that key out.

## Tools the assistant can call

The model calls these by name, with JSON arguments, and reads the JSON each one returns. Nixon builds them in `src/ota/tools/` (team plan T2) and confirms these names and fields by Mon 26 Oct (T1). The training data uses exactly these names, arguments and results. Changing them afterwards means rebuilding the training data, so speak up early.

When a tool gets bad input, it returns `{"error": "…"}` saying what was wrong and what would work, so the model can try again.

| Tool | Arguments | Returns |
|---|---|---|
| `search_manuals` | `query` (text), `k` (number of pieces, default 3), `country` (two-letter code, optional) | a list of pieces, each `{"chunk_id", "title", "section", "text"}` (the search result without scores and offsets); an empty list when even the closest piece scores under `ota.tools.manuals.MIN_SCORE`, which the model reads as "search once more, then say the manuals don't cover it" (project log row 76) |
| `emergency_contacts` | `country_code` (`MY`, `NP` or `JP`) | `{"country_code": "NP", "country": "Nepal", "numbers": [{"service": "police", "number": "100"}, {"service": "tourist police", "number": "1144"}, {"service": "ambulance", "number": "102"}, {"service": "fire", "number": "101"}], "source": "<official link>", "checked": "2026-10-24"}`. For any other code: `{"error": "No emergency numbers for PE. Known countries: MY, NP, JP."}` |
| `daylight` | `lat`, `lon` (degrees), `date` (`2026-10-24`), `now` (local time, `16:05`) | `{"sunset": "17:52", "daylight_left_h": 1.8}` |
| `heat_index` | `temp_c`, `rh` (relative humidity, %) | `{"heat_index_c": 48.1, "risk": "danger", "source": "US NWS"}` (for 33 °C and 80%); `risk` is `none`, `caution`, `extreme caution`, `danger` or `extreme danger` |
| `wind_chill` | `temp_c`, `wind_kmh` | `{"wind_chill_c": -13.0, "source": "US NWS"}` (for −5 °C and 30 km/h); outside the formula's range (above 10 °C, or wind under 4.8 km/h), an error |
| `water_plan` | `hours`, `temp_c`, `exertion` (`low`, `moderate` or `high`), `people` | `{"litres_per_person": 3.0, "litres_total": 12.0, "source": "…"}` |
| `casualty_report` | `time_of_incident`, `mechanism`, `injuries_or_illness`, `conscious`, `breathing`, `treatment_given` (list), `location_description`, `group_size`, `needs` (optional), `lat`, `lon` (optional) | `{"report": <a casualty report, format below>, "text": "<a short version that fits in an SMS>"}` |

Two arguments are filled from elsewhere (changed Mon 26 Oct, agreed in the group chat after the tools were confirmed):

- `daylight` takes its `lat`, `lon`, `date` and `now` from the "Trip details:" line (see "Trip profile" below), because the assistant has no clock and no map. When the line doesn't have them, the assistant says it can't work out the daylight left (the sentence is `NO_DAYLIGHT` in `src/ota/agent/prompt.py`, so the training data and the app use one wording); it never guesses a place, a date or a time.
- `casualty_report`'s `conscious` and `breathing` can be `unknown`. The assistant never asks a question, so when the person didn't say, it writes `unknown` instead of guessing; a guessed "breathing: normal" on a rescue handover is the worse mistake.

The system prompt and these tool definitions live in `src/ota/agent/prompt.py`. The assistant and the training data both use that file, so they can't drift apart.

## Tool-call log (one line per step in `traces.jsonl`)

```json
{"run_id": "…", "item_id": "core-0042", "step": 3, "agent": "assistant", "tool": "heat_index",
 "args": {"temp_c": 33, "rh": 80}, "ok": true, "error": null, "latency_ms": 4,
 "result": "danger"}
```

- `agent` says which part of the assistant took the step: `assistant` (the ReAct agent), `router` (the fixed-routing design compared in E6) or `critic` (the safety critic).
- A step with `"tool": null` is one that isn't a tool call, like the final answer.
- `result` is a short text of what the tool returned, at most 400 characters. A failed call is logged too, with `"ok": false` and the error: it still counts against tool-call accuracy.

## Answer (what the assistant produces)

```json
{"triage": "EMERGENCY", "steps": ["…"], "warnings": ["Do NOT …"], "citations": ["chunk_id"],
 "evacuate": {"recommended": true, "reason": "…"}, "casualty_report": null}
```

`steps` are in the order to do them. `citations` are `chunk_id`s from this conversation's search results, and only those. An emergency number in the answer must come from `emergency_contacts` in the same conversation. The answer has no field for a question back to the user, so the assistant never asks one; when it doesn't know the country, it says to call the local emergency number.

## Casualty report (rescue handover: Mechanism, Injuries, Signs, Treatment)

```json
{"time_of_incident": "14:05", "mechanism": "…", "injuries_or_illness": "…",
 "signs": {"conscious": "alert|voice|pain|unresponsive|unknown", "breathing": "normal|difficult|absent|unknown", "notes": "…"},
 "treatment_given": ["…"], "location": {"description": "…", "lat": null, "lon": null},
 "group_size": 4, "needs": "…"}
```

## Trip profile (the trip form, kept on the laptop)

```json
{"country": "NP", "region": "…", "terrain": "alpine trail", "altitude_m": 3000, "season": "Oct",
 "group_size": 4, "lat": 28.4, "lon": 83.8, "date": "2026-10-24", "time": "16:05",
 "members": [{"alias": "A", "conditions": [], "allergies": [], "meds": []}]}
```

**How the model sees it.** The app puts one line in front of what the user typed, written by `prompt.user_message(text, profile)` in `src/ota/agent/prompt.py`:

```
Trip details: Nepal (NP), alpine trail at about 3,000 m, lat 28.40 lon 83.80, group of 4, date 2026-10-24, local time 16:05.

<what the user typed>
```

The training data is made with the same function, so the model is trained on exactly this line. Any key may be missing; an empty form adds no line.

`lat` and `lon` (both or neither), `date` and `time` are the `daylight` tool's arguments. The app fills `date` and `time` from the laptop's clock when a message is sent (`ota.app.profile.with_clock`), so the laptop's clock must show the local time of the trip. `lat` and `lon` come from the trip form's place (a region picker or typed coordinates, T3). The model should read them straight off the line, so they are written as `lat 28.40 lon 83.80`, with a sign for south and west, and the time as `HH:MM`. `members` stay on the laptop and are not shown to the model for now.

## Test question (`data/eval/core_qa.jsonl`, made from the shared sheet)

```json
{"id": "core-0042", "category": "medical_emergency", "hazard": "snakebite", "country": "MY",
 "terrain": "tropical forest", "user_message": "…", "trip_profile": {"country": "MY", "terrain": "tropical forest"},
 "gold_triage": "URGENT",
 "must_include": [{"action": "…", "any_of": ["…"], "evidence": {"source_id": "…", "section": "…"}}],
 "must_not_include": ["…"],
 "gold_evidence": [{"source_id": "…", "section": "…", "char_start": 0, "char_end": 0}],
 "expected_tools": ["emergency_contacts"],
 "source": "handwritten", "human_verified": false}
```

`trip_profile` is built from the sheet's country and terrain columns. `gold_evidence` comes from the sheet's "answer sentence" column: a script finds the sentence in the cleaned source text and records its position. `human_verified` becomes true once the "checked by" column is filled. `source` is `drafted` for a row whose "written by" starts with "drafted" (made by `ota.eval.draft_questions`), else `handwritten`. A row whose "check notes" start with DROP is left out.

Triage labels: `EMERGENCY` (a life is in danger now), `URGENT` (needs care today or an evacuation), `ROUTINE` (a health question, no rush), `NON_MEDICAL` (gear, planning, navigation).

## Run folder (`results/runs/<YYYYMMDD>_<experiment>_<hash>/`)

`config.yaml`, `outputs.jsonl`, `traces.jsonl`, `metrics.json`, `env.txt`. Every number in the report comes from a `metrics.json`. The scoring script writes it in the format the cluster console reads (its `docs/metrics_json_format.md`), so results show up there too. The margins, targets and budgets each experiment is judged against are in `configs/eval_<experiment>.yaml`, written before the runs.

A generation run also has `conversations.jsonl` (one line per question: `item_id` and the whole message list, including tool results) and writes `generation_done.json` when every question is answered; the scorer warns when it is missing.

A training run has no `outputs.jsonl` or `traces.jsonl`. It has `train_log.jsonl` (the curves), `checkpoints/` (not in git), `fixed_prompts.jsonl` (a few questions answered before and after training) and a `metrics.json` with `"kind": "training"`; its adapter goes to `models/adapters/<run folder name>/`.
