# Debug log

Every real problem we hit and how we fixed it (report appendix B). Add an entry when something takes you more than 30 minutes to fix.

```markdown
### YYYY-MM-DD · <component> · <short title>
- Symptom: what we saw (paste the error or the bad output)
- Cause: what was actually wrong
- Fix: what we changed (commit or PR)
- Verification: the test or measurement that shows it's fixed
```

---

### 2026-10-23 · training · Transformers 5 has no `warmup_ratio`
- Symptom: `TrainingArguments` on the cluster's Transformers 5.20.2 no longer accepts `warmup_ratio`, which the configs use for the 3% warm-up the lectures recommend.
- Cause: Transformers 5 removed the argument. A float below 1 passed as `warmup_steps` now means a share of all steps.
- Fix: `train_sft._trainer_settings` passes `warmup_steps=float(train["warmup_ratio"])`; the console's training logger records it as `warmup_ratio` either way (61aa456, 887570e).
- Verification: the smoke run's `train_log.jsonl` meta record shows `warmup_ratio: 0.03`; `tests/test_train_sft.py` runs a whole tiny training on CPU.

### 2026-10-24 · training · `env.txt` said `base_model_revision: unknown`
- Symptom: the smoke run's `env.txt` recorded `unknown` for the base model's commit, so the run couldn't say exactly which model it had used.
- Cause: a model loaded with Transformers 5 no longer carries `_commit_hash` on its config.
- Fix: `runs.model_revision()` reads the commit from the Hugging Face cache (`refs/<revision>` names the snapshot folder) (e41edaf).
- Verification: `tests/test_runs.py::test_model_revision_is_the_commit_the_cache_holds`; the cluster's cache holds Qwen3-1.7B at 70d244cc.

### 2026-10-24 · teacher · gpt-oss thinks past its token limit, Groq answers `json_validate_failed`
- Symptom: some triage-draft requests came back as HTTP 400 with code `json_validate_failed` and an empty `failed_generation`.
- Cause: at medium reasoning effort the teacher sometimes spends more than 4,096 completion tokens thinking, leaving no room for the JSON; Groq's strict mode then rejects the reply.
- Fix: `max_completion_tokens` raised to 8,192; a reply that fails this way is a `TeacherBadReply`, which is not saved and is asked for once more with `seed + 1` (f9caf94).
- Verification: `tests/test_teacher.py::test_a_reply_that_failed_to_come_out_as_json_is_a_bad_reply_and_is_not_saved`; all 480 drafts completed.

### 2026-10-24 · SFT data · real conversations don't fit 2,048 tokens
- Symptom: in the 6-piece pilot the longest training example was 3,729 tokens and 2 of 24 conversations went over 4,096. `configs/train_lora_r16.yaml` said `max_seq_length: 2048`, and examples over the limit are dropped, not cut, so a real run would have trained on nothing.
- Cause: the system prompt and tool list alone are about 1,590 Qwen tokens; three extracts add about 2,400; a second search doubles the extracts.
- Fix: `max_tokens: 6144` in `configs/sft_data.yaml` and `max_seq_length: 6144` in `configs/train_lora_r16.yaml`, with per-device batch 2 and gradient accumulation 8 so the effective batch stays 16 inside 24 GB.
- Verification: `data/sft/report_v1.json` (`longest_tokens: 3729`); the config loads in `tests/test_train_sft.py`. GPU memory is confirmed on the first real run.

### 2026-10-24 · SFT data · the pilot was almost all emergencies
- Symptom: of 19 kept conversations, 12 were EMERGENCY, 3 URGENT, 4 ROUTINE and 0 NON_MEDICAL (`data/sft/report_v1.json`).
- Cause: the teacher chose the label itself, and first-aid extracts invite emergencies. A model trained on that escalates everything, which E7 counts as false alarms and the lectures call over-refusal.
- Fix: the generator plans the label per slot (`triage_shares` in `configs/sft_data.yaml`) and tells the teacher, which may still pick the nearest label the extract supports; the report shows what was asked for and what was written.
- Verification: `tests/test_make_sft_data.py::test_the_plan_asks_for_a_mix_of_labels`; the first full run's `report_v1.json`.
