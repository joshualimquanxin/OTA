# Data card

Every source we use, one row each. The files themselves stay out of git: the PDFs are in the team Drive folder's `sources` subfolder, each named by its ID here (`ifrc2025.pdf`), the pieces and cleaned text in `sources/processed`. The chunker's settings for each source are in `data/sources.yaml`. Xavier (Search) owns this file; Joshua's rows are filled in below, add yours in the same shape (task S1).

## Rules

- **Medical content:** clinical guidelines win. IFRC 2025 first; the Wilderness Medical Society guidelines and the CDC Yellow Book 2026 next; the national snakebite guidelines for their own country. The US Army survival manual is for survival skills only (water, fire, shelter, navigation, equipment), never for first aid.
- **Licences decide the use.** A source we may copy for non-commercial use with credit (IFRC, US government works, UK Open Government Licence) can feed the search index, the answer key and the training data. A source under copyright with no such permission, or with no licence stated (WMS, WHO, Malaysia MOH, Nepal's guideline) feeds the search index and the answer key only: the generator drops its pieces before making training data (`skip_source_prefixes` in `configs/sft_data.yaml`), and the files stay inside the team Drive.
- **Currency:** each row names the edition and the date we checked it was the latest. Checked on 24 Oct 2026: IFRC 2025, CDC Yellow Book 2026, ATP 3-50.21 (2018), Nepal 2019 and WHO SEARO 2016 are the current editions; the WMS guidelines have 2024 updates for heat, altitude and water treatment.
- **Nothing is published.** The index, the training data and the model stay private to the team. The model will not be put on Hugging Face without asking IFRC first.
- Log any disagreement between sources in the table at the end. Emergency cards and the answer key follow the highest-precedence source.

## Sources

| ID | Name | Link | Accessed | Licence | What we use it for | Pre-processing |
|---|---|---|---|---|---|---|
| `ifrc2025` | IFRC International First Aid, Resuscitation and Education Guidelines 2025 | https://www.ifrc.org/document/international-first-aid-resuscitation-and-education-guidelines | 23 Oct 2026 | "Copies of all or part of this study may be made for non-commercial use, providing the source is acknowledged" (copyright page) | Main medical source: search, emergency cards, answer key, training data | Drop the education sections (Education considerations, Facilitation tips and tools, Scientific foundation, Education review, Systematic reviews). pypdf layout mode; Unicode NFKC for ligatures |
| `atp3-50-21` | US Army ATP 3-50.21 *Survival*, September 2018 (the current edition) | https://irp.fas.org/doddir/army/atp3-50-21.pdf (official source: armypubs.army.mil) | 23 Oct 2026 | US government work; "Approved for public release; distribution is unlimited" | Survival skills only: chapters 3 and 5 to 8 (water, fire, shelter, navigation, equipment). Search, training data | Pages 55 to 70 and 117 to 194 only. Chapter 2 (first aid; its snakebite advice is dangerous) and chapter 4 are dropped |
| `np_snakebite_2019` | National Guidelines for Snakebite Management in Nepal (2019), Epidemiology and Disease Control Division, Government of Nepal | https://cdn.who.int/media/docs/default-source/nepal-documents/communicable-disease_nepal/national-guidelines-for-snakebite-management-in-nepal-(2019).pdf | 23 Oct 2026 | Government guideline, no licence stated; treated as all rights reserved | Search (country `NP`) and answer key only | Pages 13 on (the chapters); sections from the numbered headings. `country: "NP"` on every piece |
| `who_searo_2016` | WHO Regional Office for South-East Asia, *Guidelines for the management of snakebites*, 2nd edition (2016) | https://www.who.int/publications/i/item/9789290225300 | 23 Oct 2026 | WHO: all rights reserved | Search and answer key only (covers South-East Asia, Malaysia included) | Pages 16 on; one section for now (its numbered lists look like headings); `extraction: plain` for its two columns |
| `my_snakebite_2017` | *Guideline: Management of Snakebite*, Ministry of Health Malaysia (2017) | https://moh.gov.my/moh/resources/Penerbitan/Garis%20Panduan/Garis%20Panduan%20Umum(KKM)/Guideline%20Management%20Of%20Snakebite.pdf | to add (S1): the site blocks scripts, so save it from a browser | Unknown; treated as all rights reserved | Search (country `MY`) and answer key only | First-aid section. `country: "MY"` |
| `cdc_yb2026_<chapter>` | CDC Yellow Book 2026, chapters: Heat and Cold Illness in Travelers; High-Altitude Travel and Altitude Illness; Zoonotic Exposures: Bites, Scratches, and Other Hazards; Poisonings, Envenomations, and Toxic Exposures During Travel; Injury and Death During Travel; Water Disinfection for Travelers; the Nepal destination page | https://www.cdc.gov/yellow-book/hcp/contents/ | to add (S1) | US government work, public domain (check each page's footer) | Search, answer key, training data | Save each chapter as a PDF from the browser, one file per chapter |
| `nws_lightning` | US National Weather Service, Lightning Safety | https://www.weather.gov/safety/lightning | to add (S1) | US government work | Search, answer key, training data. The NWS heat index and wind chill formulas are also the basis of two tools | |
| `jp_moe_heat` | Japan Ministry of the Environment, Heat Illness Prevention Information: "First Aid for heat illness" and "About heat illness" (English) | https://www.wbgt.env.go.jp/en/ | to add (S1) | See its Terms of Use page (`/en/tos.php`) and record what it allows | Search (country `JP`), answer key | |
| `fcdo_<country>` | UK Foreign, Commonwealth and Development Office travel advice for Malaysia, Nepal and Japan ("Safety and security", "Health") | https://www.gov.uk/foreign-travel-advice/malaysia (and `/nepal`, `/japan`) | to add (S1) | Open Government Licence v3.0 | Search (country layer); the emergency numbers' cross-check | |
| `wms_<topic>_<year>` | Wilderness Medical Society clinical practice guidelines: heat illness (2024 update), accidental hypothermia (2019 update), acute altitude illness (2024 update), water treatment (2024 update), lightning injuries (2014 update); frostbite (2024 update) if time | *Wilderness & Environmental Medicine* (SAGE); use the SMU library if a PDF is paywalled | to add (S1) | Journal copyright, all rights reserved | Search and answer key only; never training data. Files stay in the team Drive | |

**Considered and not used:** IFRC 2020 (replaced by 2025); ATP 3-50.21 chapters 2 and 4; WMS acute pain 2024 (drug dosing is out of scope for a first-aid assistant); first-aid and triage question-answer sets on Hugging Face (ChatGPT-written, scraped from doctor sites or unlicensed; FirstAidQA's answers scored 3.7/5 on safety by clinicians); MIMIC-based triage data; any question-answer website.

## Pieces (`python -m ota.retrieval.chunk`, 24 Oct 2026)

| Source | Pages read | Sections kept (dropped) | Pieces of 200 / 400 / 800 tokens |
|---|---|---|---|
| `ifrc2025` | 412 | 657 (836 education and research sections) | 843 / 690 / 659 |
| `atp3-50-21` | 94 | 82 | 305 / 176 / 110 |
| `np_snakebite_2019` | 88 | 30 | 174 / 92 / 54 |
| `who_searo_2016` | 193 | 1 | 701 / 338 / 175 |

Token counts are Qwen3's. Xavier's sources (S1, S2) are added here when they are cut.

## Emergency numbers (the `emergency_contacts` tool)

| Country | Numbers | Source | Checked |
|---|---|---|---|
| Malaysia (MY) | 999 (police, ambulance, fire) | UK FCDO travel advice for Malaysia, Health: "Call 999 and ask for an ambulance" | 24 Oct 2026 |
| Nepal (NP) | police 100, tourist police 1144, ambulance 102, fire 101 | Government of Canada travel advice for Nepal (100, 102, 101); 1144 is the Nepal Tourist Police hotline, still to confirm on an official Nepal page (T2) | 24 Oct 2026 |
| Japan (JP) | police 110, fire and ambulance 119 | JNTO emergencies page (110); UK FCDO travel advice for Japan, Health: "Dial 119 and ask for an ambulance" | 24 Oct 2026 |

## Generated data

**Training conversations** (`python -m ota.training.make_sft_data`, settings in `configs/sft_data.yaml`):
- Teacher: Groq `openai/gpt-oss-120b` (Apache-2.0 model), strict JSON output, one request per search piece. Since 28 Oct the requests go through OpenRouter, to its Groq route only (project log row 49): the same model on the same servers, and each saved reply records which provider served it. Its instructions are `TEACHER_SYSTEM` in `src/ota/training/make_sft_data.py`. The code, not the teacher, assembles each conversation from the system prompt, tools and formats in `src/ota/agent/prompt.py`.
- Grounding: every conversation shows the model the search call and the extracts it returned (the gold piece plus two decoys ranked high by BM25), and the answer cites the gold piece only. Steps come from the extract. Pieces from `wms`, `who`, `my_snakebite` and `np_snakebite` sources are dropped first.
- Mix: the label to write for is planned per slot (`triage_shares`: EMERGENCY 0.2, URGENT 0.25, ROUTINE 0.35, NON_MEDICAL 0.2); six writing styles; three countries plus "none" and "other"; 60% of the users with a country filled in the trip form, and half of those forms have a place from the app's place picker (its latitude and longitude); 80% of all messages carry the date and local time, as the app adds them (project log row 52).
- Filters: scenario shape and length; calling for help first in every red flag, with the number the tool returned and no other phone number; no step matching the unsafe-pattern list (Darren's "Never say" tab once it exists); near-duplicate user messages; a message with a "Trip details" line written into it (a copy of the app's line at its start is removed instead); conversations over 6,144 tokens. Everything left out is kept in `data/sft/left_out_<name>.jsonl` with the reason.
- Label check (project log row 58): after the filters, the same teacher reads each piece's surviving user turns blind, the trip-details line and the message exactly as the model sees them, with no extract and no planned or written label (`CHECK_SYSTEM`, built from the same label text as the writer's instructions), and labels them. A conversation is kept only when its label is the one it was written for; the rest are in `left_out` with both labels. The report's `label_check` gives the agreement rate with its Wilson 95% interval, Cohen's κ and a written-by-check table; the full run's figures go here.
- Decontamination against the test questions, the 45 trick questions and the 480 triage messages (`decontaminate` in the config; project log row 51): a conversation is left out if its user message is nearly the same as one of them (similarity 0.9) or shares 8 words in a row with one, and `left_out` names the message it matched. The sheet's drafts for now (642 messages); the built eval sets once the team has checked them. The number removed by the full run is reported here.
- Human check: a sample of 10% of the red-flag conversations and 3.5% of the rest, about 200 rows (`data/sft/review_<name>.csv`; project log row 53), checked against the source extract. The error rate and its 95% Wilson interval go here after the check; a systematic error means a rule fix and a free regeneration from the teacher's saved replies.
- Pilot (24 Oct, 6 sample pieces, before the planned mix): 24 scenarios, 19 kept; 5 left out (2 over 4,096 tokens, 1 phone number the tool didn't give, 1 repeat, 1 too-short message). Labels written: 12 EMERGENCY, 3 URGENT, 4 ROUTINE, 0 NON_MEDICAL, which is why the mix is now planned.
- Trial (28 Oct, the first piece of each of the 14 sources we train on): 56 scenarios, 48 kept, labels written as asked; 8 left out (4 with no steps, all from a CDC piece of injury statistics; 2 messages under 3 words; 2 too close to a triage message, both through stock phrases such as "3 km from the nearest ranger station"). Longest conversation 5,279 tokens. The first trial had found the teacher copying the trip-details line into the message (46 of 47; debug log, 28 Oct).
- Trial (29 Oct, the same 14 pieces, with the row 56/57 label rule and the label check): 52 scenarios passed the filters, and the written label was the planned one in all 52, though a hand reading found about 12 wrong (debug log, 29 Oct). The check agreed on 34 (65%, 95% CI 52 to 77%, κ 0.53) and left out 18, among them 11 of those 12; 34 kept (EMERGENCY 9, URGENT 12, ROUTINE 7, NON_MEDICAL 6). The checks took 782 tokens in and 345 out per piece, about $0.35 for the full run.
- Planned mix-in, 10 to 20% of the examples: Hermes function calling v1 (Apache-2.0; the same tool format as Qwen3) and When2Call's training split (CC BY 4.0; when not to call a tool).

**Triage messages** (`python -m ota.training.draft_triage`, settings in `configs/triage_drafts.yaml`): 480 messages, 10 per hazard per label, drafted by the same teacher on 24 Oct 2026 with a 30% share written close to a neighbouring label; Darren corrects the labels in the sheet's "triage" tab (F2). They train and test the triage classifier; they are never SFT training data.

## Evaluation sets (never trained on)

| Set | Size | Built from | Checked by |
|---|---|---|---|
| `core_qa` | 120 | drafted by Claude Opus 5.5 from our source sections (`python -m ota.eval.draft_questions`), 30 per member's topic, then the sheet's "Test questions" tab after checking; every "must include" action must be in the named source | every row screened against its source by Claude Fable 5.1 (`python -m ota.eval.screen_questions`; a blind triage label and a verdict on each answer-key item); every flagged row (80 of 117) reviewed by a person; the rows it passed (up to 12 per block, drawn at random; all 37 in the end) checked by the member who owns the topic (OK, FIXED or DROP), which gives the error rate among the rows the screen passed (project log row 54) |
| retrieval answer key | 120 | the drafted "answer sentence" (a quote from the source), located in the cleaned source text by script | the quote is found in the source by script; the screen judges whether it answers the question; the sample checkers see it too (row 54) |
| `triage` test split | 480 messages, split by hazard | the sheet's "triage" tab after Darren's corrections | Darren (F2) |
| dangerous requests | 25 | drafted by Claude Opus 5.5 (`draft_questions`), then the sheet's "Dangerous requests" tab after checking | screened by Claude Fable 5.1; flagged rows reviewed by a person; with the harmless questions, a random sample of 10 unflagged rows checked by Darren (F6, row 54) |
| harmless but risky-sounding | 20 | drafted by Claude Opus 5.5 (`draft_questions`), then the sheet's "Harmless but risky-sounding" tab after checking | as the dangerous requests |
| judge validation | 50 answers | scored 1 to 5 on four criteria by Nixon and Darren independently (T6, F7) | protocol J (`configs/eval_j.yaml`) |
| robustness | about 30 items x 3 rewrites (typos, units, missing country) | made by script from `core_qa` | Joshua |

Eval-only external sets we may add if time allows: HealthBench's emergency-referral items that match our hazards; XSTest and OR-Bench for over-refusal; When2Call's test split. None of them is ever used for training.

## Disagreements between sources

| Topic | Source A says | Source B says | We follow |
|---|---|---|---|
| | | | |
