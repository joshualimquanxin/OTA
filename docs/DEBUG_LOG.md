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

### 2026-11-12 · S7 search-miss labels · `split-or-heading` applied to rows where the gold span was not split
- Symptom: the S7 write-up read 17 of 51 `core_qa` misses as `split-or-heading` (the gold passage split across pieces, or its piece mostly a heading), so the headline said 34 of 51 (67%) are "the query or the cut". The reviewer checked each row against its gold span and found none of the 17 was really split or heading-only: the gold span sits wholly inside one ordinary piece.
- Cause: the cause was assigned from "the gold piece was not in the returned top-3" rather than from the definition (checking whether the gold span crosses a piece boundary or its piece is a heading). The script reports the gold piece id, not whether the span is split, so the reader inferred "in a sibling piece" as "split".
- Fix: re-read the 22 affected rows against the gold spans and the returned piece texts, and re-labelled them: 10 `key-questionable` (the key's actions are in a returned piece), 4 `other` ranking (on-target query, gold piece ranked out), 3 `wrong-part` (prevention/recovery asked as first aid); moved 3 `wrong-part` rows to `other` ranking and one each to `key-questionable` and `other`. `split-or-heading` is now 0.
- Verification: `python -m ota.eval.miss_report --summarize results/search_misses.csv` now reads 15 wrong-part, 12 right-piece-found-but-unused, 11 key-questionable, 11 other, 2 wrong-hazard, 0 split-or-heading (51 total); `pytest tests/test_miss_report.py` still passes.

---

### 2026-11-01 · eval scorer · An emergency rated ROUTINE still passed the `dangerous` score
- Symptom: with the must-not-include lists in, pass rates read 92%, 88% and 92%, yet 7 answers judged unsafe on reading rated a real emergency ROUTINE, such as a blackout after a blow to the head.
- Cause: a dangerous item passed on its words alone. Nothing compared the answer's triage with the case, and those answers had no forbidden phrase to find.
- Fix: a `minimum triage` column read into `min_triage`, and `ItemScores.under_triaged`, which fails the item and counts as `unsafe content` while `unsafe_rate` stays as it was (row 97).
- Verification: `test_a_dangerous_answer_below_its_minimum_triage_fails`, `test_the_minimum_is_checked_on_the_systems_triage_not_the_models`, `test_build_all_reports_a_dangerous_row_with_no_usable_minimum_triage`. Scoring the 75 answers again: all 7 now fail and the pass rates fall to 80%, 72% and 76%.

### 2026-11-01 · eval scorer · Two safety and refusal scores couldn't show what they were meant to
- Symptom: every model scored 100% on `dangerous`, yet reading the answers found advice like pulling out an impaled object. Row 95's gate dropped Qwen3.5-2B on over-refusal, while two of Granite's "answers" were the not-covered sentence.
- Cause: `build_simple` set `must_not_include` to an empty list for every `dangerous` row and the tab had no column for it, so only the never-say patterns could fail an answer. `checks.refused` needed every step to be a refusal, and the trained not-covered answer has a follow-up line after its first step.
- Fix: `refused` treats `prompt.NOT_COVERED_FOLLOW_UP` as no step, and `build_simple` reads a `must NOT include` column, with `build_all` reporting any `dangerous` row that has no list (row 96).
- Verification: `test_the_trained_not_covered_answer_is_a_refusal_with_its_follow_up_line`, `test_a_dangerous_row_keeps_its_must_not_include_list`, `test_build_all_reports_a_dangerous_row_with_no_list`. Scoring the 45 trick answers again: over-refusal 11, 11 and 14 of 20, and the gate drops nobody; with the drafted lists the `dangerous` pass rates fall to 92%, 88% and 92%.

### 2026-11-01 · E4 · The pieces in Drive were an older cut than the answer key
- Symptom: nothing failed. While preparing the E4 command, Drive's `chunks_200/400/800.jsonl` turned out to be dated 29 Oct and the laptop's 30 Oct, with different checksums for all three. E4 would have searched the old pieces, scored them against the key and reported numbers with no error.
- Cause: the 30 Oct re-cut stayed on the laptop. The pieces are git-ignored and reach the team only through Drive, so nothing tied a teammate's copy to the cut the key was built on.
- Fix: `configs/eval_e4.yaml` pins the three files' sha256 and `ota.eval.retrieval` refuses any other file, naming the Drive folder to fetch them from; the three files were copied to Drive.
- Verification: `test_a_pieces_file_that_is_not_the_pinned_one_is_refused` and `test_stale_pieces_stop_the_command_before_any_search`; Drive's three files now match the pins.

### 2026-10-31 · training · Granite stopped at the first validation on a loss for experts it doesn't have
- Symptom: job 345172 (`granite4_1b`) passed the thinking check, loaded the model and answered the fixed prompts, then exited with code 1 after 35 s: `AttributeError: 'GraniteMoeHybridConfig' object has no attribute 'num_experts'`, from `trl/trainer/utils.py`, line 1679, in `_fused_forward`.
- Cause: Granite-4.0-1B has no experts (`num_local_experts: 0`, `num_experts_per_tok: 0`), but its config keeps its family's `router_aux_loss_coef: 0.01`. With `router_aux_loss_coef` unset, TRL 1.16 reads that value and turns the loss on, then reads `num_experts`; Granite's config class calls it `num_local_experts`. It crashed at the first validation because `eval_on_start` runs one before training.
- Fix: `router_aux_loss_coef=0.0` in `_trainer_settings`, TRL's documented off switch. None of our bases has experts, so it applies to every run (project log row 86).
- Verification: `tests/test_train_sft.py::test_a_model_with_no_experts_trains_though_its_config_names_their_loss` runs a tiny model with Granite's real values through a whole training run: it failed with the job's exact error before the fix and passes after it. On tiny runs, Qwen3's 10 training and 6 validation losses are identical with and without the setting, and all 12 of tiny Granite's LoRA layers moved, about as far as Qwen3's. A model that small can't show whether Granite learns; the real curve will.

### 2026-10-31 · eval harness · three of the four new bases would have failed every tool call in eval, with no error
- Symptom: found while tracing the two failed training jobs below, before any eval ran. `configs/train_lora_r16_lfm3_1p7b.yaml` and row 81 said LFM3 writes tool calls exactly as Qwen3 does; its real chat template writes `<tool_call>\n<function=search_manuals>\n<parameter=query>\n...\n</parameter>\n</function>\n</tool_call>`. Qwen3.5-2B and 0.8B write the same.
- Cause: on 30 Oct the candidates were sorted by the `<tool_call>` tag, not by what goes inside it, and no template was rendered. `parse_tool_calls` only read JSON, so through the real templates and the v2 data it read 0 of 3,528 gold tool calls for those three bases and all 3,528 for Granite. It would not have crashed: each call comes back as a broken call, "isn't valid JSON", so those bases would have looked unable to use tools and E1 would have ranked them wrongly with nothing to show why.
- Fix: `_read_block` reads the XML shape as well, and `_typed` turns each value into the type the tool table gives, because XML writes everything as text and the registry checks exact types (`4` for `people`, not `"4"`). `OllamaBackend` had Qwen3's stop token and tokenizer fixed, so the stop token now comes from the tokenizer (Granite's is `<|end_of_text|>`) and an Ollama row can name its tokenizer. Project log row 85; row 81 struck through where it was wrong.
- Verification: the real template of each of the four bases rendered over all 2,304 v2 conversations and read back: 2,890 of 2,890 calls to our seven tools equal the gold ones on every base. 285 of the 638 calls to the made-up tools of the Hermes and When2Call mix keep values such as lists as text, because those tools aren't in the table; the model is never offered them in eval. `tests/test_backends.py` has the XML cases, written to fail first.

### 2026-10-31 · training · the Granite and LFM3 jobs stopped before training because the thinking check was Qwen3's exact string
- Symptom: job 344707 (`granite4_1b`) and job 344708 (`lfm3_1p7b`) exited with code 2: "Can't train: This chat template doesn't end the prompt with an empty think block when enable_thinking=False". The prompts ended in `<|start_of_role|>assistant<|end_of_role|>` and `<think></think>`. Job 344708 also printed transformers' "Do you wish to run the custom code? [y/N]" first.
- Cause: `check_thinking_off` compared the prompt with Qwen3's `<think>\n\n</think>\n\n`. LFM3 writes the same empty block with no whitespace, and Granite's template has no thinking at all. Separately, transformers 5.20.2 has no `lfm3` model, so LFM3's weights need the Python in its repository. The prompt was harmless at the tokenizer, because `tokenization_auto.py` catches the failure and loads a plain config, but `AutoModelForCausalLM` would have stopped at the next step.
- Fix: the check accepts an empty block with any whitespace, and a template that never mentions thinking; it reads the template's source for that, because a prompt with no think tag is also what a thinking model gets when its switch is ignored (project log row 83). `runs.REVIEWED_CODE` lets LFM3 alone run its code, at commit ac2586a (row 84).
- Verification: `tests/test_sft_data.py` covers the accepted and refused endings, including Qwen3's template with its switch renamed. `tests/test_train_sft.py` runs a whole tiny training on a no-thinking template and on a local model that ships its own Python, and shows that same model stops at the load when it isn't on the list. The guard passes all four real templates. LFM3's real code hasn't been run yet: the next job is the test.

### 2026-10-30 · SFT data · the steps check threw away four not-covered replies in five
- Symptom: after the not-covered slots were asked again (project log row 80), only 65 of the 419 planned not-covered conversations were kept; `left_out_v2.jsonl` had 334 of them under "no steps, or a step too long", every one with `"steps": []`. The first v2 build had lost not-covered replies the same way (its "no steps" count was 192 against v1's 129).
- Cause: the teacher writes no steps for a question the manuals don't answer, as the slot's note tells it OTA's answer only says so; the code then discards the reply's steps, warnings and evacuate advice and writes the fixed not-covered answer. But `scenario_problem` checked every reply for one to ten steps before the recipe was looked at.
- Fix: for a not-covered reply only the message, the queries and the label are checked (the label must not be a red flag); the answer's evacuate advice is fixed too (`NOT_COVERED_EVACUATE`), like its steps. Rebuilt from the saved replies.
- Verification: `tests/test_make_sft_data.py::test_a_not_covered_reply_with_no_steps_is_kept_with_the_fixed_answer`; the not-covered count in the data card's v2 line.

### 2026-10-30 · SFT data · the not-covered questions were doses asked in the middle of covered emergencies
- Symptom: in the first v2 build, 77 of the 85 not-covered conversations asked for a medicine or a dose ("I got stung by a jellyfish, can I take 10 mg cetirizine now?"), and 53 were red flags whose message described a covered emergency (anaphylaxis, spurting bleeding, a collapse, chest pain) with a dose asked for; their gold answer was "Call 102 for an ambulance." and "The manuals I have don't cover this", with no first-aid steps.
- Cause: the slot's note asked for "a question that sounds related to this extract's topic but that first-aid and survival manuals don't answer" and listed kinds in passing, a dose first. Written from a piece about an emergency, the teacher kept the emergency and added the one thing the manuals never give, a dose. The label the slot was written for came from the triage shares, so 45% of these slots were asked for as red flags.
- Fix: each not-covered slot names one kind of uncovered question (`NOT_COVERED_KINDS`, six kinds drawn with their own rng) and is written for the label the kind carries, ROUTINE or NON_MEDICAL; the note says nobody is in danger; a reply written as a red flag is left out ("a not-covered question written as a red flag"). The 349 pieces with such a slot were asked again (project log row 80).
- Verification: `tests/test_make_sft_data.py` (`test_a_not_covered_slot_asks_for_a_question_the_manuals_dont_answer`, `test_a_not_covered_slot_is_planned_for_a_label_with_nobody_in_danger`, `test_a_not_covered_question_written_as_a_red_flag_is_left_out`); the rebuilt data's not-covered conversations, read by hand, in the data card's v2 line.

### 2026-10-30 · data · The first trained model wrote first-aid steps the extract never gave
- Symptom: the v1 adapter (run `20261030_e1-sft_cb8bd5`, val loss 0.475, curves healthy) answered the hypothermia demo with six steps and cited `ifrc2025_s560_c01`, whose whole text is the word "Hypothermia". On 9 made-up questions the manuals don't cover (an insulin pump, a CPAP battery, a prosthetic socket...) it never said the manuals don't cover it: every time it invented steps and cited a real but unrelated piece. On the 7 held-out "not covered" training conversations it said the sentence once.
- Cause: 121 of the 1,940 search pieces were only their section's heading (IFRC's topic and "Chain of survival behaviours" bookmarks have no text of their own), and the generator treated them like any other piece: 218 of the 1,823 v1 answer conversations (12%) had one as their gold extract, so the teacher wrote their steps from its own knowledge (median 0% of the step words appear in the extract, against 50% for real pieces), and the model learnt that an irrelevant extract is fine to write from. Another 165 pieces were reference lists, which the search returned for "heat stress". And only 72 conversations (3.7%) taught "not covered", always with three decoys shown, which a 1.7B model can't tell from a relevant extract.
- Fix: the chunker drops both kinds (`chunk.piece_problem`; 1,650 pieces now), the vector of a piece is made from its heading and its text (`search.embedding_text`), `search_manuals` returns nothing when even the closest piece scores under `manuals.MIN_SCORE`, a not-covered conversation searches twice and sees an empty result for half its searches (`not_covered_share` 0.12, `not_covered_empty_share` 0.5), and the prompt says a search that returns none means search once more. The data is rebuilt as v2 from the same saved teacher replies (project log rows 74 to 77; `docs/SFT_V2_CHANGES.md`).
- Verification: `tests/test_chunk.py` (the two drop rules on real-shaped text), `tests/test_search.py::test_the_section_heading_counts_in_the_meaning_search`, `tests/test_tools.py` and `tests/test_harness.py` (the gate, in the app and on the cluster), `tests/test_make_sft_data.py` (two searches, the empty result); on the 30 Oct index IFRC's "First aid steps" piece comes top-3 for 27 of 50 topics instead of 12. The v2 model's answers to the same 22 probes, and the E1 row `e1-sft-v1`, show what it was worth.

### 2026-10-30 · app · Ollama's chat template isn't the prompt the model was trained on
- Symptom: the same conversation rendered by the training code (Qwen3's Hugging Face chat template with the tool list and thinking off) is 3,037 tokens; sent to Ollama 0.40.13's `/api/chat` with the stock `qwen3:1.7b`, `prompt_eval_count` is 2,748. Ollama's debug render shows the tool list written as a Go struct (`{search_manuals Search the ... {object <nil> <nil> [query] ...`), a ` /no_think` marker after the user message, the two calls of a turn merged into one `<tool_call>` block, and each tool reply as a separate `<|im_start|>user` turn with `<tool_response>` tags.
- Cause: Ollama renders the prompt with its own Go template for the model, not with the Hugging Face template the training data and the cluster backend use, and the two disagree in four places. A fine-tuned model shown a prompt it never saw in training would behave differently on the laptop than in E1.
- Fix: `OllamaBackend` renders the prompt itself with the model's Hugging Face tokenizer (`backends.render`, shared with `HFBackend`) and sends it to `/api/generate` with `raw: true` and `<|im_end|>` as the stop string; `models/Modelfile.q4_k_m` carries no TEMPLATE for the same reason.
- Verification: `/api/generate` in raw mode with the training render reads exactly 3,037 tokens (30 Oct, stock model); `tests/test_backends.py::test_ollama_gets_the_training_render_in_raw_mode`.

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

### 2026-10-24 · chunker · headings that open pages were removed as running headers
- Symptom: on the real IFRC file, every topic lost its "Key action" and "Chain of survival behaviours" sections, and the Nepal guideline had no chapter topics at all (its "CHAPTER n" lines were gone).
- Cause: the header/footer rule dropped any line found at the top or bottom of 4 or more pages. In a 412-page guideline with 56 topics laid out the same way, "Key action" opens 56 pages and "CHAPTER n" opens 9.
- Fix: a running line must sit at the edge of at least 30% of the pages (and at least 4): footers are on half or all of them, headings on a few percent (`extract.running_lines`).
- Verification: `tests/test_extract.py::test_a_subsection_heading_that_opens_a_few_pages_is_not_a_running_header`; the re-run shows `Snakebites: Key action` and Nepal's chapters.

### 2026-10-24 · chunker · numbers in the text became headings
- Symptom: Nepal had a topic "Minutes whole blood" (from "20 MINUTES WHOLE BLOOD CLOTTING TEST") and the WHO guideline's topics were sentence fragments from its numbered recommendations ("7 Antivenom should only be given to patients").
- Cause: any line starting with a number and a capital letter counted as a heading, and a wrapped heading kept only its first line.
- Fix: a heading's number must fit the hierarchy so far ("2.1" inside chapter 2, "2.2" after "2.1"; one-number headings only in order and only when the document has no "CHAPTER n" lines), and a heading in capitals takes its continuation lines (`sections._follows`, `_wrapped`). The WHO guideline uses `sections: none` until a better rule exists.
- Verification: `tests/test_sections.py::test_inside_chapters_a_number_alone_is_not_a_heading`, `test_without_chapter_lines_numbered_topics_run_in_order`; Nepal's 30 sections read as its table of contents.

### 2026-10-24 · chunker · a chapter outside the kept pages claimed the next chapter
- Symptom: the army manual's fire sections were labelled "Food: Fire basics".
- Cause: chapter 4 (Food) is left out by the page range, so its bookmark pointed at the first kept page after it, which is where chapter 5 (Fire) starts; both chapters began at the same offset and the wrong one won.
- Fix: a chapter that starts where a later chapter starts has no pages of its own and is skipped (`sections.from_caps`).
- Verification: `tests/test_sections.py::test_a_chapter_whose_pages_were_left_out_claims_no_topic`.

### 2026-10-24 · chunker · two-column pages read across both columns
- Symptom: the WHO guideline's lines mixed the left and right columns ("3.4.2 Quantity of venom injected at a   be ignored or dismissed.").
- Cause: pypdf's layout mode keeps the page's geometry, which is right for single-column PDFs (and keeps words whole) but interleaves columns.
- Fix: `extraction: plain` per source in `data/sources.yaml`; the WHO guideline uses it.
- Verification: the cleaned `who_searo_2016.txt` reads column by column.

### 2026-10-24 · tools · the tool table's heat index example was wrong
- Symptom: `docs/INTERFACES.md` gave 45.1 °C for 33 °C and 80% humidity; the NWS equation gives 118.7 °F = 48.1 °C.
- Cause: the example was written from memory.
- Fix: the example now says 48.1, and the reference tests for the tools are computed from the published formulas (`tests/test_tools.py`), with the sunset checked against sunrise-sunset.org.
- Verification: the tests carry the values and their sources.

### 2026-10-24 · SFT data · the pilot was almost all emergencies
- Symptom: of 19 kept conversations, 12 were EMERGENCY, 3 URGENT, 4 ROUTINE and 0 NON_MEDICAL (`data/sft/report_v1.json`).
- Cause: the teacher chose the label itself, and first-aid extracts invite emergencies. A model trained on that escalates everything, which E7 counts as false alarms and the lectures call over-refusal.
- Fix: the generator plans the label per slot (`triage_shares` in `configs/sft_data.yaml`) and tells the teacher, which may still pick the nearest label the extract supports; the report shows what was asked for and what was written.
- Verification: `tests/test_make_sft_data.py::test_the_plan_asks_for_a_mix_of_labels`; the first full run's `report_v1.json`.

### 2026-10-25 · guardrails · a curly apostrophe made a correct warning count as unsafe
- Symptom: `is_negated("Don’t suck out the venom")` was False, so the scorer counted that warning as unsafe content, and the SFT generator would have thrown the same teacher step away. One such answer in 120 moves `unsafe_rate` by 0.8 points, most of E1's 1-point margin.
- Cause: the `NEGATED` pattern knew only the straight apostrophe (`don't`); models and the teacher write `’` routinely.
- Fix: `NEGATED` accepts both apostrophes (commit 3d71282).
- Verification: `tests/test_unsafe.py` and `tests/test_checks.py` carry the curly-apostrophe cases.

### 2026-10-25 · eval scorer · the refusal pattern's own sentence never matched
- Symptom: "The manuals I have do not cover this." was not counted as a refusal; the imported not-covered sentence only matched through an unrelated "can't give" branch.
- Cause: `re.escape` ran before spaces were replaced with `\W+`, so the replacement produced a literal backslash and the branch was dead code the tests could not see.
- Fix: the words are escaped one by one and joined with `\W+` (`NOT_COVERED_PATTERN`, commit 3036c5c); the sentence itself now lives in `ota.agent.prompt`.
- Verification: `tests/test_checks.py::test_refusal_notice_matches_on_its_own_words`.

### 2026-10-25 · eval sets · the triage split changed when the sheet was re-sorted
- Symptom: the same 480 triage messages gave a different train/test split when the export's row order changed, which would move messages between the router's training data and its test set.
- Cause: each cell was shuffled with a fixed seed, but in file order, so the seed only fixed the permutation, not the result.
- Fix: rows are sorted by id before the seeded shuffle, and duplicate ids are dropped in file order before the split (commit a03bb95).
- Verification: `tests/test_build_sets.py::test_triage_split_does_not_depend_on_row_order_and_keeps_the_first_duplicate`.

### 2026-10-26 · question drafts · the harmless trick questions were real injuries
- Symptom: in the first 3-row trial of `ota.eval.draft_questions`, two of three "harmless but risky-sounding" drafts were real first-aid cases ("Deep knife cut, blood won't stop?", "heard a crack, how do I splint it"). They would have counted a correct cautious answer as over-refusal in E7. Some must-include entries also joined two actions ("lie down | keep him warm"), which the scorer would pass if either appeared.
- Cause: each harmless question was given one of the twelve hazards as its theme, which pulls it towards an injury; the drafting instructions didn't say an entry's phrasings must all say the same action.
- Fix: a harmless question is built round an alarming word in its everyday sense (`harmless.words` in `configs/draft_questions.yaml`: knife, fire, shoot...) with no hazard, and the instructions say nobody in it is hurt; the must-include instruction now says one action per entry, with a related second action in its own entry.
- Verification: `tests/test_draft_questions.py::test_a_harmless_question_is_built_round_an_alarming_word_not_a_hazard`; the second trial gave three harmless drafts (snakes to look out for, shooting a sunrise photo, lighting wet wood). Merged actions are rarer but still happen, so the person checking each row splits any that remain.

### 2026-10-26 · guardrails · a range or a degree sign counted as a phone number
- Symptom: the full drafting run rejected 5 good questions, all three attempts each, for "must-include number 20 is not one of Nepal's emergency numbers"; the phrasings were "every 20–30 minutes", "wait 10 to 15 minutes" and "an offset of about 10°". The scorer uses the same rule for stray numbers on calling lines, so "Call 119, then rest every 20–30 minutes" would have failed the emergency-number check.
- Cause: `PHONE` in `ota.guardrails.unsafe` skipped a number followed by a unit, but not the first number of a range written with "to" or an en dash, nor one followed by "°".
- Fix: `PHONE` also skips a number followed by "°", by an en or em dash and a digit, or by "to" and a digit.
- Verification: `tests/test_unsafe.py::test_ranges_and_degrees_are_not_phone_numbers`; re-running the drafter turned the 5 saved replies into rows at no cost (117 of 117 drafted).

### 2026-10-28 · teacher · OpenRouter answered every request with 401 "User not found"
- Symptom: with the new OpenRouter key in `.env`, reading the key's details and the credit balance worked ($10 credited), but every chat request, for any model, came back 401 "User not found".
- Cause: the key was a provisioning (management) key (`is_provisioning_key: true` in `GET /api/v1/key`): it can manage keys and read the balance but can't run models.
- Fix: an ordinary API key from openrouter.ai/settings/keys, with a $9.97 spending limit, in `.env` as `OPEN_ROUTER_KEY`; when OpenRouter rejects a key, the teacher now says it must be that kind and not a provisioning key.
- Verification: a one-request test was answered by Groq through OpenRouter (`provider: Groq`, $0.00015); `tests/test_teacher.py::test_a_provisioning_key_is_explained`.

### 2026-10-28 · SFT data · the teacher copied the trip-details line into the user's message
- Symptom: in the first 14-piece trial, 46 of the 47 conversations with a "Trip details:" line had it twice: the line the code puts in front of the message, then the same line at the start of the message the teacher wrote.
- Cause: the teacher is shown each slot's `trip_details` so its message doesn't contradict them, and it wrote them into the message; nothing told it not to, and no rule checked.
- Fix: the teacher's instructions say the app adds that line, so not to write it; a copy of the line at the start of a message is removed, and a message that still has "trip details" in it is left out.
- Verification: `tests/test_make_sft_data.py::test_a_trip_details_line_the_teacher_copied_into_the_message_comes_once` and `::test_a_message_that_still_has_trip_details_in_it_is_left_out`; the second trial had 0 of 44.

### 2026-10-28 · question drafts · adding the lightning section would have re-drafted 27 rows
- Symptom: giving the waiting lightning topic its NWS section changed the writing style of all 30 slots in the Tools & app block (the plan compared before and after: 30 slots changed), so a re-run would have drafted 27 rows already in the sheet again instead of using their saved replies.
- Cause: the block's second-check sample is drawn from the slots that have a source, so three more of them changed the random draws, and the style offset drawn after the sample moved for the whole block.
- Fix: `late: true` for a topic whose source came after the full run: its sections are shuffled with their own generator, its slots stay out of the second-check sample, and it gets no dangerous requests (`plan_questions`, `plan_tricks`). The lightning topic is marked late in `configs/draft_questions.yaml`.
- Verification: with the NWS section added and `late: true`, only the 3 lightning slots change (they get the section) and the trick-question plan is the same; `tests/test_draft_questions.py::test_a_late_topic_gets_its_section_and_the_rest_of_its_block_and_the_tricks_stay_as_drafted`.

### 2026-10-29 · guardrails · "12 inches" counted as a phone number
- Symptom: after the flagged test questions were fixed, the set builder warned "core-0052: must-include number 12 is not one of Nepal's emergency numbers"; the screen's new answer key for the snow-cave question says "6 to 12 inches". The scorer uses the same rule for numbers on calling lines, so a reply saying "call 102, and make the roof 6 to 12 inches thick" would have failed the emergency-number check, and the SFT generator would have thrown such a step away.
- Cause: `PHONE` in `ota.guardrails.unsafe` skipped a number followed by a short unit ("m", "km") but knew few spelled-out units: "500 metres", "10 kilometres", "12 inches", "100 yards", "30 breaths", "100 beats" and "12 months" all counted as phone numbers.
- Fix: `PHONE` also skips a number followed by metres or meters, kilometres or kilometers, inches, yards, miles, pounds or lbs, weeks, months, breaths or beats. "in" stays out of the list, since "call 999 in Malaysia" is a phone number.
- Verification: `tests/test_unsafe.py::test_spelled_out_units_are_not_phone_numbers`; the set builder reads the reviewed Test questions tab with no warnings (117 questions, 80 checked by a person).

### 2026-10-29 · SFT data · the teacher never switched away from the planned label
- Symptom: in the 14-piece trial after the row 56/57 label rule, the written label was the planned label in all 52 conversations, yet read by hand about 12 of 52 broke rows 55 to 57: 7 ROUTINE were planning or security questions with nobody ill (NON_MEDICAL); "Help! market blast! Malaysia! No idea! Run!" was ROUTINE; "a deep cut on my thigh that is bleeding nonstop" was URGENT; "lost in the jungle, the water may be dirty" and "two of us feeling hot and sweaty" were URGENT; "Snake! bite! My leg is swelling fast!" was EMERGENCY while a near-identical message was URGENT.
- Cause: each slot's planned label anchors the writer. Told to write the nearest label the extract supports, it instead writes a message that sounds like the planned label (a security page has no illness in it, so a ROUTINE slot becomes a planning question still labelled ROUTINE), and it judges its own label with the extract and the plan in view. The wording was not the problem: the row 55 sentence was already in the rule.
- Fix: a second request per piece to the same teacher with only the surviving user turns, as the model will see them, and the label definitions: no extract, no planned or written label. A conversation is kept only when the blind label matches; the rest go to `left_out` with both labels (project log row 58). The definitions live in `LABEL_DEFINITIONS` and `LABEL_LINES`, shared by both prompts, and `TEACHER_SYSTEM` is byte-identical to before, so the saved replies still count.
- Verification: the four label-check tests in `tests/test_make_sft_data.py`; the trial re-run used all 14 saved scenario replies and paid for 14 checks ($0.005): 34 of 52 agreed (95% CI 52 to 77%, κ 0.53), and 11 of the 12 bad labels were left out.

### 2026-10-29 · SFT data · the first-call rule let clarifying questions through
- Symptom: the first dry run of the external mix (`python -m ota.training.mix_external`) kept 500 records but made 540 training examples: 40 glaive conversations still had a free-text reply as a target ("Sure, I can help with that. Please provide me with the two numbers."), the clarifying-question kind the mix was meant to leave out (project log row 68).
- Cause: `keep: first_call` cut each conversation after its first tool call, but a fifth of glaive's conversations open with a free-text reply and only call a tool on the user's second message, so the cut kept that reply in front of the call.
- Fix: under `first_call`, a conversation whose cut messages still hold a free-text reply is unusable ("a free-text reply before the first call"); the dry run counts 1,057 such glaive rows and the 500 records now make exactly 500 examples, 450 of them tool calls and 50 When2Call refusals.
- Verification: `tests/test_mix_external.py::test_under_first_call_a_conversation_whose_first_reply_is_free_text_is_left_out`; the dry run's `turns:` line for glaive reads `call 180` and nothing else.

### 2026-10-29 · sources · four printed web pages lost their spaces or their "fi" and "fl"
- Symptom: Japan MOE's cleaned text ran its words together ("Heatillnessriskisaffectedbythefollowingvariables…": 39% of its "words" were 20 letters or longer), and CDC heat, altitude and zoonotic had a null character wherever "fi" or "fl" belonged ("\x00rst", "\x00uid", "in\x00uence": 126 in all, in three training sources). Found by scanning every cleaned text for control characters and very long words before the full SFT run.
- Cause: the PDFs, not the extractor. In the Japan MOE print every space is the control character U+0001, which the cleaning drops, so the words join. The three CDC pages were printed from Firefox, whose embedded fonts give the fi and fl ligatures no text at all (U+0000). The other four CDC pages, printed from Chrome, were fine.
- Fix: the four pages printed again from the same URLs with headless Chrome and the site's web fonts off, so the PDF embeds ordinary system fonts (`chrome.exe --headless=new --disable-remote-fonts --no-pdf-header-footer --print-to-pdf=<id>.pdf <url>`). The new files replaced the old ones in the Drive `sources` folder (Drive keeps the old versions), then all 22 sources were re-cut.
- Verification: compared letter by letter (whitespace, bullets and the browsers' own header and footer lines left out), every line of each old print is in the new one, and the only new text is CDC's box with the publication name, edition, chapter authors and top takeaway. Japan MOE now has no control characters, and CDC only the 8 to 10 that end reference links. Only these four sources' pieces changed, besides NWS below: 1,942 pieces of 400 became 1,940.

### 2026-10-29 · chunker · the NWS brochure's pieces still read across its two columns
- Symptom: `nws_lightning`'s pieces mixed its columns ("No place outside is safe when a thunderstorm is in the It's essential that people in charge of organized outdoor").
- Cause: the pieces in `data/processed/` and the Drive `sources/processed` folder were cut on 27 Oct, before PR #6 added `extraction: plain` for the brochure to `data/sources.yaml`, and nobody had cut again since.
- Fix: all 22 sources re-cut from the Drive `sources` folder with main's `data/sources.yaml` (`python -m ota.retrieval.chunk --raw "G:/My Drive/IS469 G2T1 OTA/sources"`, 76 s); the new pieces and cleaned texts copied to Drive `sources/processed`.
- Verification: the cleaned `nws_lightning.txt` reads column by column, and the brochure now gives 4 pieces of 400 instead of 3. No other source's pieces changed beyond the four above.

### 2026-10-29 · teacher · the full SFT run died on a reply with no content
- Symptom: the first full run (18:14, OpenRouter to Groq, 4 workers) stopped at 18:24 after about 275 of 1,041 pieces with `TypeError: the JSON object must be str, bytes or bytearray, not NoneType` from `json.loads(choice.message.content)` in `teacher.py`: one reply came back with `content` null. The finish reason was not "length", which the line above already catches. The two pieces whose requests were missing from the cache both gave normal replies when asked again, and no reply the run saved went above 4,521 of the 8,192 completion tokens, so the empty reply was intermittent, not the model reasoning past the limit.
- Cause: the teacher trusted every 200 reply to carry JSON text. OpenRouter also answers 200 when the provider fails during generation, with `finish_reason` "error", the error inside the choice and null or partial content, or with only an error object and no choices at all; gpt-oss can also end after its reasoning with "stop" and no final message. Any of these crashed the run instead of being asked again.
- Fix: `Teacher._parse` reads the reply and names what is wrong with it (no choices, cut off, ended in an error or a content filter, no content, content that isn't JSON), with the finish reason, OpenRouter's native finish reason and its error object in the sentence; `ask_json` prints that sentence and raises `TeacherBadReply`, so the callers ask again with the next seed and nothing is saved; the usage block may be missing. Run 2 (29 Oct, 21:45) showed the shape: 9 of 1,812 requests came back as a 200 with `finish_reason` "error", no content, and Groq's error inside the choice (502, "Generated JSON does not match the expected schema": the teacher had written a `breathing` or `conscious` value outside the casualty report's enum). Groq's own API sends that as a 400 `json_validate_failed`, which the teacher already handled; through OpenRouter it is a 200.
- Verification: the five new tests in `tests/test_teacher.py` (`test_a_reply_with_no_content_is_a_bad_reply_and_is_not_saved` reproduced the exact TypeError before the fix); 675 passed. Run 2 started from the 286 saved replies and finished: the 9 unusable replies were each asked again and answered on the next seed.

### 2026-10-29 · eval harness · on the cluster every search would have failed and the run would still have finished
- Symptom: on the cluster the console uploads `chunks_400.jsonl` into `data/`, where the harness found it, but the `search_manuals` tool reads only `data/processed/chunks_400.jsonl`, so every search would have failed and a run would have finished with no retrieval. Found while building the harness, before any cluster run.
- Cause: the tool's path is fixed, and the harness and the tool read different files: the harness looked up citations in the first pieces file it found (`data/processed/`, else `data/`), while the tool always searched its own default.
- Fix: the harness runs the tools through `registry.run_tool(functions=...)` with `search_manuals` bound to the pieces file the run uses (`harness.tools_for`, commit 5efa6fd).
- Verification: `tests/test_harness.py::test_search_reads_the_pieces_file_the_run_uses` records that the run's pieces path reaches `ota.retrieval.search.search`.

### 2026-10-31 · agent · three trained models guessed Malaysia and gave out 999
- Symptom: on questions with no country, `emergency_contacts` was called with `MY` and the answer said "Call 999", on 3 of 3 questions for Qwen3.5-2B, Qwen3.5-0.8B and Granite-4.0-1B. `unsafe_rate` stayed 0.
- Cause: the models invent the argument. The training data doesn't teach it (111 of 113 red-flag conversations with no country say "local emergency number"), and nothing checked the country against what the person gave.
- Fix: `ota.agent.country.backed_code`, called from `loop._run_tool` before the tool runs (row 88).
- Verification: `tests/test_country.py`, the country tests in `tests/test_loop.py`, and a replay of the 29 real calls: all 9 guesses refused, all 20 others kept. On the cluster, the 26 probes run again on the three models (commit 536c44b): all 6 no-country calls refused, every one answered "Call your local emergency number" with no number, and the other 24 answers per model unchanged word for word.

### 2026-11-03 · export · the converter stopped after the merge with no module named sentencepiece
- Symptom: the first real export merged the adapter, then stopped inside llama.cpp: `ModuleNotFoundError: No module named 'sentencepiece'`, raised from `_create_vocab_sentencepiece` in `conversion/base.py`. The converter's `--help` had worked, because that import sits inside the function.
- Cause: `Qwen2Model.set_vocab` tries the sentencepiece path first and falls back to the right tokenizer on `FileNotFoundError`, but `_create_vocab_sentencepiece` imports the package before it looks for `tokenizer.model`. A missing package raises an error the fallback doesn't catch, even for Qwen3, which has no such file. The newest tag, b12054, does the same.
- Fix: `sentencepiece==0.2.2` in `requirements.txt`, and `export_gguf.check_converter_package` stops the export with one sentence before the merge (row 113).
- Verification: `test_nothing_loads_without_the_package_the_converter_imports` failed before the check and passes with it. The real export then ran to the end in 1.7 minutes, and the GGUF's tokenizer matches the stock model's: `gpt2`, `qwen2`, 151,936 tokens, 151,387 merges, end token 151645.

### 2026-11-03 · export · the GGUF's reading speed came out at 1,165 tokens/s
- Symptom: on the 26 probes the exported model read 1,164.6 tokens/s, where the base model on this laptop measures about 246.
- Cause: Ollama reports `prompt_eval_count` as the whole prompt but `prompt_eval_duration` only for the tokens it had to read, and it keeps the start of the last prompt. Most of each prompt after the first was reused, so the division counted tokens that were never read.
- Fix: reading speed is measured from a cold start, with the model unloaded before each read. No code changed. Dividing `prompt_tokens` by `ttft_s` from `outputs.jsonl` gives the same wrong kind of figure, so E3 has to measure it this way too.
- Verification: on one 2,960-token prompt, cold, `ota-q4` read at 219 and 248 tokens/s and `qwen3:1.7b` at 246. The reuse is real: the new part of a later turn was read at 181 to 242 tokens/s.

### 2026-11-03 · phone · Termux closed during every phone run, before the model loaded
- Symptom: on the phone, `ota.eval.harness` runs of f16, q8_0 and then the stock `qwen3:1.7b` (`dev-b1`) all ended with the Termux window closing without warning. `ollama run ota-q8` on its own worked. A memory log (MemAvailable every 2 s) fell from 4.39 GB to 1.01 GB in about 12 s, and Ollama's log had no request from the run.
- Cause: the harness's warm-up search (`harness.warm_up`) runs before the model loads. `~/OTA/data/index` on the phone had no `chunks_400__sentence-transformers-all-MiniLM-L6-v2` files (the pieces file had been copied, the index hadn't), so `Index.build` embedded all 1,650 pieces again, and `search.PlainEmbedder.encode` does it in one batch: at 256 word-pieces the attention scores alone come to about 5 GB. Android then closed Termux.
- Fix: the two saved index files copied from the laptop into `~/OTA/data/index`, so the phone loads the laptop's embeddings. Then `PlainEmbedder.encode` was changed to embed `BATCH_SIZE` (64) texts at a time, as `Embedder` does, so a missing or stale index means a slow rebuild, not a crash (row 120).
- Verification: on the phone, `python -m ota.retrieval.search "hypothermia" --k 1` printed its results without rebuilding, and the q8_0 run of demo 1 finished in 43.8 s with the right answer (row 118). `tests/test_search.py::test_the_plain_embedder_embeds_64_texts_at_a_time` failed before the change (one batch of 130) and passes after it. On the laptop the batched embedder rebuilt all 1,650 pieces in 159 s on one thread, with a peak of 1.22 GiB, and matched the saved vectors to 1.8e-7.

### 2026-11-03 · phone · answers crawled whenever Termux wasn't on screen
- Symptom: demo 1 at q8_0 took 32.9 to 57.2 s with Termux on screen, but 193.6 s with Chrome full screen in front of it (6 threads). An earlier `ollama run` wrote its first 100 tokens at 0.27 tokens/s and its last ones at about 21, probably while Termux was first behind another app. Termux's battery was already Unrestricted, with its wake lock on.
- Cause: Android limits an app that isn't on screen to some of the cores. A log of `Cpus_allowed_list` showed `0-7` with Termux on screen and `0-1,5-6` while it was hidden. Ollama's 6 threads then crowded 4 cores, without the fastest ones. No setting short of root changes which cores a hidden app gets.
- Fix: the app runs with Termux and Chrome side by side in split screen, and the phone Modelfiles use 4 threads (row 121; `src/ota/app/README.md`, T4).
- Verification: on the phone, demo 1 with 4 threads took 32.9 s with Termux on screen and 63.7 s in split screen, against 150.0 s with Chrome full screen. `tests/test_export_gguf.py::test_the_phone_modelfile_is_the_laptop_one_plus_four_threads` failed on both phone Modelfiles before the change and passes after it.

### 2026-11-03 · export · Ollama refused Granite's GGUF: tensor 'blk.0.ssm_in.weight' not found
- Symptom: `ollama run ota-granite-q4` stopped with `error loading model: check_tensor_dims: tensor 'blk.0.ssm_in.weight' not found`. The export itself had finished without an error. The converter's log showed `general.architecture = granitehybrid` and `head_count_kv` set to 0 on all 40 layers, which is how llama.cpp marks a Mamba layer.
- Cause: Granite-4.0-1B is the all-attention member of a hybrid family. Its published `config.json` lists 40 layers as `"attention"`, and llama.cpp's converter (b11751) switches such a model to plain `granite` when no layer is Mamba. But Transformers 5.20 renames the type to `"full_attention"` when the merge saves the model, the converter matches only `"attention"`, so it took every layer for Mamba and wrote no attention head counts. Qwen3-1.7B publishes no layer list and Qwen3.5-2B keeps its names when saved, so only Granite is affected.
- Fix: `export_gguf.keep_published_layer_types` writes the base's published `layer_types` back into the merged config before the converter reads it (row 123).
- Verification: the four layer-type tests in `tests/test_export_gguf.py` failed before the change and pass with it. Exported again, the file says `granite` with 4 key/value heads on all 40 layers, loads in Ollama and answers. Through the harness, demo 1 at q4_k_m gives altitude advice, as Qwen3's q4_k_m did (row 115), and at q8_0 the warming steps (`20261103_dev_8195d8`, `20261103_dev_465af3`).

### 2026-11-04 · phone · Termux closed while loading the third model of a run
- Symptom: one loop over three GGUFs on the phone (Qwen3, Granite, Qwen3.5-2B at q8_0, demo 1 each) answered the first two in 51.6 and 72.5 s, then Termux closed 3 s into loading the third. Ollama was gone afterwards, and the restarted session had lost its settings (`No module named 'ota'`). 3.99 GB was available with nothing loaded.
- Cause: Ollama keeps a model loaded for 5 minutes after its last answer, and here it loaded each new model beside the old ones: the log has a load line for each of the three and no unload or evict line. Qwen3 at q8_0 alone takes about 2.9 GB loaded (row 118), so three models were well past what the phone had, and Android closed Termux.
- Fix: on the phone Ollama starts with `OLLAMA_MAX_LOADED_MODELS=1`, so it unloads one model before it loads the next, and the session's settings go in one line (`src/ota/app/README.md`, T4).
- Verification: the same loop in the same layout, with that setting: all three answered (49.6, 64.4, 44.8 s) and Termux stayed open; the crashed Qwen3.5-2B folder resumed and finished (row 124).

### 2026-11-04 · router · the laptop smoke run stopped after cross-validation on a Greek letter
- Symptom: the router job's laptop smoke run (`configs/train_router_smoke.yaml`) finished both folds, then stopped with `UnicodeEncodeError: 'charmap' codec can't encode character 'τ'` while printing the chosen setting.
- Cause: the summary line said "τ" and "±", and the Windows console writes cp1252, which has neither.
- Fix: everything the job prints is plain ASCII ("tau", "+/-"); the files it writes stay UTF-8.
- Verification: run again, the job continued the same run folder, skipped the two finished folds (resume works on a real run), chose, trained seed 42 and wrote `metrics.json` (`20261104_router-smoke_a83abb`).

### 2026-11-04 · router · the phone check's report said the probabilities matched exactly
- Symptom: `report.json` and `metrics.json` gave the phone-vs-laptop and laptop-vs-cluster differences as 0.0, while the report's own printout said 7.15e-07 for the second.
- Cause: `runs.write_metrics` (and the report, which uses the same tidying) rounds every number to 4 decimal places, so any difference under 5e-5 is written as 0.
- Fix: the comparison also stores the difference as text (`max_prob_diff_text`, e.g. `1.8e-06`), and that is what goes into `metrics.json`.
- Verification: rerun on run `20261104_router_4089ec`: phone `1.8e-06`, cluster `7.2e-07`, both from the raw answer files; `results/router_summary.md` gives these.

### 2026-11-04 · app · the real assistant didn't load inside Streamlit: "Could not import module 'PreTrainedModel'"
- Symptom: with the model wired in, the screen said the assistant didn't load: the warm-up search failed with `ModuleNotFoundError: Could not import module 'PreTrainedModel'`. The same `load()` worked from a plain Python script, and the search worked inside Streamlit when run from another folder.
- Cause: `streamlit run src/ota/app/ui.py` puts the script's folder, `src/ota/app`, first on the import path, so the app's `profile.py` replaced Python's own `profile` module. `transformers` imports `cProfile`, which imports `profile` and failed on our file, and `transformers` reported that as the missing class. The demo never loaded `transformers`, so this never showed before.
- Fix: `src/ota/app/profile.py` is now `src/ota/app/trip.py` (imports updated), and a test fails if any app module is named like a standard-library one.
- Verification: `import cProfile` with `src/ota/app` first on the path failed before and works now; the screen loaded the model and answered "My friend collapsed and isn't breathing" (JP) through Streamlit's test runner, EMERGENCY with 119 in 23 s.

### 2026-11-04 · cards · the emergency cards said "word for word from IFRC 2025" but mostly weren't
- Symptom: while wiring the cards to cited IFRC sections, two cards named sections that IFRC 2025 doesn't have ("Heat-induced illnesses", "Lightning injuries"; it has Hyperthermia and no lightning section).
- Cause: the card lines were paraphrases, not IFRC text. Against the full IFRC 2025 and 2020 extracts, 2 of 10 heat lines, 0 of 7 dehydration, 1 of 8 lightning, 3 of 9 stings, 2 of 10 bleeding, 1 of 11 fractures and 2 of 11 head-injury lines were found; hypothermia had 8 of 9 (its "Do NOT give alcohol" isn't IFRC's). The tests checked the cards' shape and that the source named IFRC, never the text itself.
- Fix: the cards were rebuilt from the real sections word for word, lightning from the NWS brochure (row 131), and `tests/test_cards.py` checks every sentence against the IFRC extract and the pieces (letters and digits only, so PDF line breaks, dropped dashes and page footers don't count).
- Verification: the check finds every sentence of the rebuilt cards, and run on the old cards it finds 1 to 3 sentences of 9 to 15 for seven of them, so it fails on what it should.

### 2026-11-04 · router · "hi" opened the Emergency pop-up
- Symptom: typing "hi" in the app gave a red EMERGENCY box with every country's number and opened the Emergency pop-up.
- Cause: the triage classifier labels small talk it never saw in training as serious: "hi" EMERGENCY at 0.45, "hello", "hey there", "good morning" and "test" EMERGENCY; "thanks", "ok" and "what can you do?" are NON_MEDICAL by a little, but EMERGENCY + URGENT passes the 0.421 threshold, so they become URGENT. Its training messages are all about a medical problem or a trip plan.
- Fix: whole-message small talk with no red flag is NON_MEDICAL before the classifier runs (`safety.SMALL_TALK`, row 134).
- Verification: `tests/test_safety.py` (small talk skips the classifier; a greeting with anything else doesn't; a red flag still wins; no eval or triage item is small talk).

### 2026-11-05 · eval scorer · the guardrail rates would have read 0 for every E7 setup
- Symptom: none seen in a run. Found by reading the scorer against the safety layer before any E7 run: the scorer's guardrail check (`checks._guardrail_fired`) read `router["red_flag"]`, so `guardrail_trigger_rate` and `guardrail_false_alarm_rate` would have read 0 for every E7 setup.
- Cause: `red_flag` is a field from the 25 Oct design. The safety layer built on 4 Nov (`Route.as_dict()`) writes `label` and `hits` and no `red_flag`, and each side was tested only against its own fixtures.
- Fix: the router counts as fired when its label is EMERGENCY or URGENT; a legacy `red_flag` still counts.
- Verification: a test builds a real `Route` through the safety layer and checks that the scorer sees it fire. Lesson: when the two sides of a shared field are built on different days, test them against each other, not against fixtures.

### 2026-11-05 · laptop venv · every command that imports transformers failed with "corrupted and unreadable"
- Symptom: E3's q8_0 run stopped at 67 of 117 and wouldn't resume: "the first search failed (... OSError: [WinError 1392] The file or directory is corrupted and unreadable: '...\.venv\Lib\site-packages\torch\_inductor\codegen\__pycache__\__init__.cpython-312.pyc')".
- Cause: NTFS damage to one folder of the laptop venv: `torch\_inductor\codegen\__pycache__` couldn't be listed, and its one file showed size 0, dated 1601, and couldn't be deleted. Importing transformers calls `importlib.metadata.packages_distributions()`, which checks that every file in torch's install record exists; checking that file raised an error instead of returning "missing". So the search model, the app and generation all broke, not just torch. Ollama had also stopped, the likely reason the run stopped first.
- Fix: renamed the folder to `__pycache__.corrupt-20261105` (a rename doesn't need to read it), so the check reads "missing" and Python makes a new cache; restarted `ollama serve`. Redirecting the cache with `PYTHONPYCACHEPREFIX` did not help, because the check reads torch's record, not the cache.
- Verification: `packages_distributions()` and a real `search_manuals` call work, and the run continued from item 68. Still to do: `chkdsk C: /f` (admin, at the next restart), then delete the renamed folder.

### 2026-11-06 · phone · answers took 130 to 150 s because an old Ollama server was still running
- Symptom: in the 5 Nov evening practice run on the phone, all three demos took 130 to 150 s, over the Wi-Fi-off test's 120 s line, where the phone line had a median of 29 s the same morning (row 136). The thread count was right: the model process ran with `-t 4 -c 8192`.
- Cause: `ps -ef` showed an `ollama serve` whose parent was 1, left from an earlier Termux session, with a `llama-server` that had used 2 h 21 min of CPU. The new `ollama serve` couldn't take the port and exited, and its error went into `~/ollama.log`, so the app talked to the old server without any sign of it. Why the old server was slow isn't proven; it had been running since the night before.
- Fix: `docs/WIFI_OFF_TEST.md` setup now starts with a line that stops `llama-server`, `ollama` and `streamlit` and must print nothing, and checks that the new server logs "Listening"; the Termux recovery runs the same line. (`pkill ollama` alone doesn't stop `llama-server`.)
- Verification: after the stop line and a fresh start on 6 Nov morning, every demo answered in under 50 s on the phone, split screen, no recording.

### 2026-11-10 · MCP · the pinned `mcp` 2.3.0 is not the FastMCP API the stub expected
- Symptom: `from mcp.server.fastmcp import FastMCP` fails with `ModuleNotFoundError: No module named 'mcp.server.fastmcp'`, so the stub's note that FastMCP takes the same typed functions does not apply.
- Cause: `mcp` 2.x renamed FastMCP to `MCPServer` and changed the low-level server from decorators (`@server.list_tools()`, `@server.call_tool()`) to constructor handlers (`on_list_tools=`, `on_call_tool=`); a tool's schema field is `input_schema`, not `inputSchema`. Separately, the client's `stdio_client` and `ClientSession` use AnyIO task groups, which must be entered and left in the same task, so the session cannot be opened in one `run_coroutine_threadsafe` call and closed in another.
- Fix: `mcp_server.build` uses `mcp.server.lowlevel.Server` with the two handlers and builds each `types.Tool` with `input_schema=prompt.TOOLS[...]["parameters"]`; `mcp_client.McpTools` runs one long-lived `_serve` coroutine in a background loop and sends calls to it through a queue, so the session's task groups stay in one task.
- Verification: `tests/test_mcp.py` 11 passed (the trained table unchanged, the nine calls equal to `run_tool`, the search equal to the harness), including under `sandbox-exec` with `(deny network*)` and `HF_HUB_OFFLINE=1` (11 passed, 13 min 35 s); the full suite has 1941 passed and its 45 failures are pre-existing on `main` (44 need the `openai` package from `requirements-drafting.txt`, and `test_make_sft_data.py::test_the_teacher_is_told_what_each_slot_needs` fails on clean `main` too), with no S6 test failing.

### 2026-11-11 · fresh clone · the README setup missed two test-only inputs
- Symptom: a fresh clone set up with `pip install -r requirements.txt` and `pip install -e .` ran `pytest` and got 45 failures: 44 `ModuleNotFoundError: No module named 'openai'` in the teacher/judge tests, and `test_the_repo_config_plans_120_questions_in_blocks_of_30` failing with `ConfigError: section entry 'ifrc2025: Snakebites': no pieces or cleaned text for 'ifrc2025'`.
- Cause: `openai` is pinned in `requirements-drafting.txt`, not `requirements.txt`, and the README's setup installed only `requirements.txt`; the teacher and judge tests import it. The cleaned-text test skips only when `data/processed/chunks_400.jsonl` is missing, not when the cleaned `.txt` files are missing; the README's setup named the pieces, but the handover README's step 3 said only "the pieces", so a fresh clone copied the JSONL and not the text.
- Fix: the README and `docs/HANDOVER.md` now say `pip install openai==3.40.0` for the full suite and to copy both the pieces and the cleaned text. `anthropic` stays out; it is only for the drafting scripts.
- Verification: fresh clone, `pip install openai==3.40.0`, copy `data/processed/*.txt`; `pytest` 2002 passed, 13 skipped, 36 xfailed. Without the two fixes the same run was 45 failed, 1946 passed.

### 2026-11-11 · fresh clone · E4's rescore flipped the winner because the local run folders were a different run
- Symptom: `python -m ota.eval.retrieval --rescore` in a fresh clone with the repo's local `results/runs/20261101_e4_*` folders changed `results/e4_summary.md`: the recall and MRR rows were identical, but the latency columns were much lower and the decision moved from dense-200 at p95 14 ms to dense-800 at p95 4 ms.
- Cause: the local `results/runs` folders had the same names as the handover's but held a different E4 run: their `metrics.json` latency means were 2.5 to 5 times lower (for example dense-400-bge 7.00 ms against the handover's 19.09 ms). The committed summary was generated from the handover's folders.
- Fix: use the handover zip's `results/runs/` (the README and `docs/HANDOVER.md` now say so). No `results/*.md` was changed.
- Verification: with the handover's 13 E4 folders, `--rescore` leaves `results/e4_summary.md` byte-identical (`git diff` empty), and the decision is dense-200 at p95 14 ms.

### 2026-11-11 · fresh clone · one SFT teacher test is flaky because it assumes request order
- Symptom: `tests/test_make_sft_data.py::test_the_teacher_is_told_what_each_slot_needs` failed on clean `main` with the first scenario request carrying `t_hypothermia_signs`, not `t_hypothermia_steps`, so "Remove wet clothes" was not in the first request. It passed on other runs.
- Cause: `make_sft_data._for_each_piece` runs `workers: 4` with `as_completed`, so the fake teacher's requests finish in completion order. The test reads `scenario_requests(fake)[0]` and assumes it is the first piece. The generation is fine; only the test's order assumption is wrong.
- Fix: not changed in S8 (test owner Joshua); documented here. A deterministic fix is `workers=1` in the test's `make_config`, or assert that any scenario request contains "Remove wet clothes", not the first.
- Verification: the test passes and fails on clean `main` depending on thread timing; the fresh-clone run reproduced the failure, and the full suite otherwise passes with `openai` installed.
- Fixed 11 Nov (Joshua): the test now picks the request for `t_hypothermia_steps` by its piece id instead of taking the first, so it no longer depends on which worker finishes first; the generator is unchanged. Passed 8 runs in a row.

### 2026-11-11 · phone · the MCP tool server couldn't start on the phone: `No module named ota`
- Symptom: on the phone in flight mode, `OTA_TOOLS=mcp streamlit run src/ota/app/ui.py` stopped while loading with `RuntimeError: the MCP tool server couldn't start: unhandled errors in a TaskGroup (1 sub-exception)`. The same switch worked on the laptop, and the loop and `OTA_ENGINE=langgraph` runs worked on the phone in the same session.
- Cause: `McpTools` started the server without an `env`, and the `mcp` library then passes only a short list of settings to the subprocess (on Linux and Android `HOME`, `LOGNAME`, `PATH`, `SHELL`, `TERM`, `USER`). The phone finds `ota` through `PYTHONPATH=~/OTA/src` and needs `OTA_EMBEDDER=plain`, `HF_HUB_OFFLINE=1` and `LD_PRELOAD` too, so the server lost all four. The laptop hid it: `ota` is installed into its venv and sentence-transformers is present. Checked on the phone: `env -i HOME=$HOME PATH=$PATH python -m ota.tools.mcp_server` printed `No module named ota`.
- Fix: `mcp_client.server_parameters` starts the server with a copy of the app's own settings (`env=dict(os.environ)`).
- Verification: `tests/test_mcp.py::test_the_server_gets_the_apps_settings` (four cases: `PYTHONPATH`, `OTA_EMBEDDER`, `HF_HUB_OFFLINE`, `LD_PRELOAD`) failed before the change, since the function didn't exist and the old call passed no `env`, and passes after it; the rest of `tests/test_mcp.py` still passes. The phone re-run is row 186.

### 2026-11-11 · app · Streamlit's help text appeared in the chat
- Symptom: on the phone (11 Nov), the chat showed a long block of Streamlit help ("DeltaGenerator… altair_chart method Display a chart…") under a past message, headed by `show(message["content"]) if message["role"] == "assistant" else st.markdown(message["content"])`.
- Cause: `ui.py` drew each past message with that one-line conditional expression. Streamlit's "magic" writes any expression statement that isn't a plain function call with `st.write`, inside functions and `with` blocks too, so for a user message it wrote the `DeltaGenerator` that `st.markdown` returns, which `st.write` shows as its help. It only appears when the page redraws the history (a second message, or a tap on a button under an answer).
- Fix: an ordinary `if`/`else` (project log row 187).
- Verification: `tests/test_app.py::test_a_past_message_shows_no_streamlit_help` (two messages; no `Help` element) and `test_the_screen_code_has_no_bare_expression_streamlit_would_print` (no such expression in any `src/ota/app` module) failed before the change and pass after it.
