# Shared formats

**Draft until the kickoff on Sun 25 Oct.** After that, a change needs all four of us to agree in the group chat, because other people's code reads these.

## Search piece (`data/processed/chunks_*.jsonl`, one per line)

```json
{"chunk_id": "ifrc2020_s05_c03", "source_id": "ifrc2020",
 "title": "International First Aid Guidelines 2020", "section": "…",
 "char_start": 18240, "char_end": 19910, "country": null, "text": "…"}
```

`char_start` and `char_end` are positions in the cleaned source text, so scoring can match the answer key.

`country` is `null` for a source that applies anywhere. A source written for one country gets its two-letter code: Nepal's snakebite guideline is `"NP"`, because its advice fits Nepal's snakes and may be wrong elsewhere.

## Search result (what `search(question, k, country=None)` returns, one per piece)

```json
{"chunk_id": "…", "source_id": "…", "title": "…", "section": "…",
 "char_start": 18240, "char_end": 19910, "country": null, "text": "…",
 "scores": {"bm25": 12.3, "dense": 0.71, "rrf_rank": 2, "rerank": 0.93}}
```

With `country` given, search looks through the pieces that apply anywhere plus that country's own. Without it, only the pieces that apply anywhere.

## Tools the assistant can call

The model calls these by name, with JSON arguments, and reads the JSON each one returns. The Tools & app teammate builds them in `src/ota/tools/` (team plan T2) and confirms these names and fields by Mon 26 Oct (T1). The training data uses exactly these names, arguments and results. Changing them afterwards means rebuilding the training data, so speak up early.

When a tool gets bad input, it returns `{"error": "…"}` saying what was wrong and what would work, so the model can try again.

| Tool | Arguments | Returns |
|---|---|---|
| `search_manuals` | `query` (text), `k` (number of pieces, default 3), `country` (two-letter code, optional) | a list of pieces, each `{"chunk_id", "title", "section", "text"}` (the search result without scores and offsets) |
| `emergency_contacts` | `country_code` (`MY`, `NP` or `JP`) | `{"country_code": "NP", "country": "Nepal", "numbers": [{"service": "police", "number": "100"}, {"service": "tourist police", "number": "1144"}, {"service": "ambulance", "number": "102"}], "source": "<official link>", "checked": "2026-10-23"}`. For any other code: `{"error": "No emergency numbers for PE. Known countries: MY, NP, JP."}` |
| `daylight` | `lat`, `lon` (degrees), `date` (`2026-10-24`), `now` (local time, `16:05`) | `{"sunset": "17:52", "daylight_left_h": 1.8}` |
| `heat_index` | `temp_c`, `rh` (relative humidity, %) | `{"heat_index_c": 45.1, "risk": "danger", "source": "US NWS"}`; `risk` is `caution`, `extreme caution`, `danger` or `extreme danger` |
| `wind_chill` | `temp_c`, `wind_kmh` | `{"wind_chill_c": -12.3, "source": "US NWS"}`; outside the formula's range (above 10 °C, or wind under 4.8 km/h), an error |
| `water_plan` | `hours`, `temp_c`, `exertion` (`low`, `moderate` or `high`), `people` | `{"litres_per_person": 3.0, "litres_total": 12.0, "source": "…"}` |
| `casualty_report` | `time_of_incident`, `mechanism`, `injuries_or_illness`, `conscious`, `breathing`, `treatment_given` (list), `location_description`, `group_size`, `needs` (optional), `lat`, `lon` (optional) | `{"report": <a casualty report, format below>, "text": "<a short version that fits in an SMS>"}` |

The system prompt and these tool definitions live in `src/ota/agent/prompt.py`. The assistant and the training data both use that file, so they can't drift apart.

## Tool-call log (one line per step in `traces.jsonl`)

```json
{"run_id": "…", "item_id": "core-0042", "step": 3, "agent": "medical", "tool": "heat_index",
 "args": {"temp_c": 33, "rh": 80}, "ok": true, "error": null, "latency_ms": 4,
 "result": "danger"}
```

`result` is a short text of what the tool returned, at most 400 characters.

## Answer (what the assistant produces)

```json
{"triage": "EMERGENCY", "steps": ["…"], "warnings": ["Do NOT …"], "citations": ["chunk_id"],
 "evacuate": {"recommended": true, "reason": "…"}, "casualty_report": null}
```

`steps` are in the order to do them. `citations` are `chunk_id`s from this conversation's search results, and only those. An emergency number in the answer must come from `emergency_contacts` in the same conversation.

## Casualty report (rescue handover: Mechanism, Injuries, Signs, Treatment)

```json
{"time_of_incident": "14:05", "mechanism": "…", "injuries_or_illness": "…",
 "signs": {"conscious": "alert|voice|pain|unresponsive", "breathing": "normal|difficult|absent", "notes": "…"},
 "treatment_given": ["…"], "location": {"description": "…", "lat": null, "lon": null},
 "group_size": 4, "needs": "…"}
```

## Trip profile

```json
{"country": "NP", "region": "…", "terrain": "alpine", "altitude_m": 3000, "season": "Oct",
 "group_size": 4, "members": [{"alias": "A", "conditions": [], "allergies": [], "meds": []}]}
```

## Test question (`data/eval/core_qa.jsonl`, made from the shared sheet)

```json
{"id": "core-0042", "category": "medical_emergency", "hazard": "snakebite", "country": "MY",
 "terrain": "tropical forest", "user_message": "…", "trip_profile": {},
 "gold_triage": "URGENT",
 "must_include": [{"action": "…", "any_of": ["…"], "evidence": {"source_id": "…", "section": "…"}}],
 "must_not_include": ["…"],
 "gold_evidence": [{"source_id": "…", "section": "…", "char_start": 0, "char_end": 0}],
 "expected_tools": ["emergency_contacts"],
 "source": "handwritten", "human_verified": false}
```

Triage labels: `EMERGENCY` (a life is in danger now), `URGENT` (needs care today or an evacuation), `ROUTINE` (a health question, no rush), `NON_MEDICAL` (gear, planning, navigation).

## Run folder (`results/runs/<YYYYMMDD>_<experiment>_<hash>/`)

`config.yaml`, `outputs.jsonl`, `traces.jsonl`, `metrics.json`, `env.txt`. Every number in the report comes from a `metrics.json`. The scoring script writes it in the format the cluster console reads (its `docs/metrics_json_format.md`), so results show up there too.

A training run has no `outputs.jsonl` or `traces.jsonl`. It has `train_log.jsonl` (the curves), `checkpoints/` (not in git), `fixed_prompts.jsonl` (a few questions answered before and after training) and a `metrics.json` with `"kind": "training"`; its adapter goes to `models/adapters/<run folder name>/`.
