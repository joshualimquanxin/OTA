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
