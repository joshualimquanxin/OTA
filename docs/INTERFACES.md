# Shared formats

**Draft until the kickoff on Sun 25 Oct.** After that, a change needs all four of us to agree in the group chat, because other people's code reads these.

## Search piece (`data/processed/chunks_*.jsonl`, one per line)

```json
{"chunk_id": "ifrc2020_s05_c03", "source_id": "ifrc2020",
 "title": "International First Aid Guidelines 2020", "section": "…",
 "char_start": 18240, "char_end": 19910, "text": "…"}
```

`char_start` and `char_end` are positions in the cleaned source text, so scoring can match the answer key.

## Search result (what `search(question, k)` returns, one per piece)

```json
{"chunk_id": "…", "source_id": "…", "title": "…", "section": "…",
 "char_start": 18240, "char_end": 19910, "text": "…",
 "scores": {"bm25": 12.3, "dense": 0.71, "rrf_rank": 2, "rerank": 0.93}}
```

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
