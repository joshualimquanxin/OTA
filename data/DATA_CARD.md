# Data card

Every source we use, one row each. The files themselves stay out of git: the PDFs go in the team Drive folder's `sources` subfolder, each named by its ID here (`ifrc2025.pdf`), the pieces and cleaned text in `sources/processed`. The chunker's settings for each source are in `data/sources.yaml`. Xavier (Search) owns this file; Joshua's four rows and Xavier's 18 S1 rows are filled in. Add future sources in the same shape.

## Rules

- **Medical content:** clinical guidelines win. IFRC 2025 first; the Wilderness Medical Society guidelines and the CDC Yellow Book 2026 next; the national snakebite guidelines for their own country. The US Army survival manual is for survival skills only (water, fire, shelter, navigation, equipment), never for first aid.
- **Licences decide the use.** A source we may copy for non-commercial use with credit (IFRC, US government works, UK Open Government Licence, Japan MOE's Public Data License 1.0) can feed the search index, the answer key and the training data. Japan MOE requires a source citation. A source under copyright with no such permission, or with no licence stated (WMS, WHO, Malaysia MOH, Nepal's guideline) feeds the search index and the answer key only: the generator drops its pieces before making training data (`skip_source_prefixes` in `configs/sft_data.yaml`), and the files stay inside the team Drive.
- **Currency:** each row names the edition and the date we checked it was the latest. Checked on 24 Oct 2026: IFRC 2025, CDC Yellow Book 2026, ATP 3-50.21 (2018), Nepal 2019 and WHO SEARO 2016 are the current editions; the WMS guidelines have 2024 updates for heat, altitude and water treatment, and the 2019 hypothermia and 2014 lightning updates are the latest in this set. The S1 additions were saved on 27 Oct 2026: CDC Yellow Book 2026, UK FCDO advice, Japan MOE (© 2006-2025), NWS lightning safety, the Malaysia MOH snakebite guideline and the WMS updates above.
- **Nothing is published.** The index, the training data and the model stay private to the team. The model will not be put on Hugging Face without asking IFRC first.
- Log any disagreement between sources in the table at the end. Emergency cards and the answer key follow the highest-precedence source.

## Sources

| ID | Name | Link | Accessed | Licence | What we use it for | Pre-processing |
|---|---|---|---|---|---|---|
| `ifrc2025` | IFRC International First Aid, Resuscitation and Education Guidelines 2025 | https://www.ifrc.org/document/international-first-aid-resuscitation-and-education-guidelines | 23 Oct 2026 | "Copies of all or part of this study may be made for non-commercial use, providing the source is acknowledged" (copyright page) | Main medical source: search, emergency cards, answer key, training data | Drop the education sections (Education considerations, Facilitation tips and tools, Scientific foundation, Education review, Systematic reviews). pypdf layout mode; Unicode NFKC for ligatures |
| `atp3-50-21` | US Army ATP 3-50.21 *Survival*, September 2018 (the current edition) | https://irp.fas.org/doddir/army/atp3-50-21.pdf (official source: armypubs.army.mil) | 23 Oct 2026 | US government work; "Approved for public release; distribution is unlimited" | Survival skills only: chapters 3 and 5 to 8 (water, fire, shelter, navigation, equipment). Search, training data | Pages 55 to 70 and 117 to 194 only. Chapter 2 (first aid; its snakebite advice is dangerous) and chapter 4 are dropped |
| `np_snakebite_2019` | National Guidelines for Snakebite Management in Nepal (2019), Epidemiology and Disease Control Division, Government of Nepal | https://cdn.who.int/media/docs/default-source/nepal-documents/communicable-disease_nepal/national-guidelines-for-snakebite-management-in-nepal-(2019).pdf | 23 Oct 2026 | Government guideline, no licence stated; treated as all rights reserved | Search (country `NP`) and answer key only | Pages 13 on (the chapters); sections from the numbered headings. `country: "NP"` on every piece |
| `who_searo_2016` | WHO Regional Office for South-East Asia, *Guidelines for the management of snakebites*, 2nd edition (2016) | https://www.who.int/publications/i/item/9789290225300 | 23 Oct 2026 | WHO: all rights reserved | Search and answer key only (covers South-East Asia, Malaysia included) | Pages 16 on; one section for now (its numbered lists look like headings); `extraction: plain` for its two columns |
| `my_snakebite_2017` | *Guideline: Management of Snakebite*, Ministry of Health Malaysia (2017) | https://moh.gov.my/moh/resources/Penerbitan/Garis%20Panduan/Garis%20Panduan%20Umum(KKM)/Guideline%20Management%20Of%20Snakebite.pdf | 27 Oct 2026 | Unknown; treated as all rights reserved | Search (country `MY`) and answer key only | Pages 1 to 113; whole guideline (includes hospital/antivenom management; pre-hospital and first-aid content is present throughout and the guideline is kept whole to preserve context for search/answer key use in this scope); `sections: none` for now; `country: "MY"` on every piece |
| `cdc_yb2026_heat` | CDC Yellow Book 2026: Heat and Cold Illness in Travelers | https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/heat-and-cold-illness-in-travelers.html | 27 Oct 2026 | US government work, public domain | Search, answer key, training data | Pages 1 to 8; one chapter; `sections: none` for now |
| `cdc_yb2026_altitude` | CDC Yellow Book 2026: High-Altitude Travel and Altitude Illness | https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/high-altitude-travel-and-altitude-illness.html | 27 Oct 2026 | US government work, public domain | Search, answer key, training data | Pages 1 to 9; one chapter; `sections: none` for now |
| `cdc_yb2026_zoonotic` | CDC Yellow Book 2026: Zoonotic Exposures: Bites, Scratches, and Other Hazards | https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/zoonotic-exposures.html | 27 Oct 2026 | US government work, public domain | Search, answer key, training data | Pages 1 to 6; one chapter; `sections: none` for now |
| `cdc_yb2026_poisonings` | CDC Yellow Book 2026: Poisonings, Envenomations, and Toxic Exposures During Travel | https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/poisonings-envenomations-and-toxic-exposures-during-travel.html | 27 Oct 2026 | US government work, public domain | Search, answer key, training data | Pages 1 to 10; one chapter; `sections: none` for now |
| `cdc_yb2026_injury` | CDC Yellow Book 2026: Injury and Death During Travel | https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/injury-and-death-during-travel.html | 27 Oct 2026 | US government work, public domain | Search, answer key, training data | Pages 1 to 6; one chapter; `sections: none` for now |
| `cdc_yb2026_water` | CDC Yellow Book 2026: Water Disinfection for Travelers | https://www.cdc.gov/yellow-book/hcp/preparing-international-travelers/water-disinfection-for-travelers.html | 27 Oct 2026 | US government work, public domain | Search, answer key, training data | Pages 1 to 6; one chapter; `sections: none` for now |
| `cdc_yb2026_nepal` | CDC Yellow Book 2026: Nepal destination page | https://www.cdc.gov/yellow-book/hcp/asia/nepal.html | 27 Oct 2026 | US government work, public domain | Search (country `NP`), answer key, training data | Pages 1 to 6; one destination page; `country: "NP"`; `sections: none` |
| `nws_lightning` | US National Weather Service, Lightning Safety (two-page brochure) | https://www.weather.gov/safety/lightning | 27 Oct 2026 | US government work (NOAA/NWS), public domain | Search, answer key, training data. The NWS heat index and wind chill formulas are also the basis of two tools | Pages 1 to 2; saved brochure, not the full web page; `sections: none` |
| `jp_moe_heat` | Japan Ministry of the Environment, Heat Illness Prevention Information: About heat illness (English) | https://www.wbgt.env.go.jp/en/doc_prevention.php | 27 Oct 2026 | Public Data License 1.0 (PDL 1.0); cite MOE; see https://www.wbgt.env.go.jp/en/tos.php | Search (country `JP`), answer key, training data | Pages 1 to 2; "About heat illness" text; `sections: none`. First Aid image (`heatillness_checksheet.png`) kept separately. Source: "Source: Ministry of the Environment Heat Illness Prevention Information website (https://www.wbgt.env.go.jp/en/doc_prevention.php)". Created by editing Heat Illness Prevention Information (Ministry of the Environment) (same URL); edited by the OTA team. |
| `fcdo_my` | UK FCDO travel advice for Malaysia: Safety and security; Health | https://www.gov.uk/foreign-travel-advice/malaysia/safety-and-security and https://www.gov.uk/foreign-travel-advice/malaysia/health | 27 Oct 2026 | Open Government Licence v3.0 | Search (country `MY`), answer key, training data | Pages 1 to 12; Safety and security + Health merged; `sections: none` |
| `fcdo_np` | UK FCDO travel advice for Nepal: Safety and security; Health | https://www.gov.uk/foreign-travel-advice/nepal/safety-and-security and https://www.gov.uk/foreign-travel-advice/nepal/health | 27 Oct 2026 | Open Government Licence v3.0 | Search (country `NP`), answer key, training data | Pages 1 to 12; Safety and security + Health merged; `sections: none` |
| `fcdo_jp` | UK FCDO travel advice for Japan: Safety and security; Health | https://www.gov.uk/foreign-travel-advice/japan/safety-and-security and https://www.gov.uk/foreign-travel-advice/japan/health | 27 Oct 2026 | Open Government Licence v3.0 | Search (country `JP`), answer key, training data | Pages 1 to 13; Safety and security + Health merged; `sections: none` |
| `wms_heat_2024` | Wilderness Medical Society clinical practice guidelines: Prevention and Treatment of Heat Illness, 2024 update | https://doi.org/10.1177/10806032241227924 | 27 Oct 2026 | Journal copyright, all rights reserved (© Wilderness Medical Society / SAGE) | Search and answer key only; never training data | Pages 1 to 16; `extraction: plain` (two columns); `sections: none`; file stays in the team Drive |
| `wms_hypothermia_2019` | Wilderness Medical Society clinical practice guidelines: Out-of-Hospital Evaluation and Treatment of Accidental Hypothermia, 2019 update | https://doi.org/10.1016/j.wem.2019.10.002 | 27 Oct 2026 | Journal copyright, all rights reserved (© Wilderness Medical Society / SAGE) | Search and answer key only; never training data | Pages 1 to 23; `extraction: plain` (two columns); `sections: none`; file stays in the team Drive |
| `wms_altitude_2024` | Wilderness Medical Society clinical practice guidelines: Prevention, Diagnosis, and Treatment of Acute Altitude Illness, 2024 update | https://doi.org/10.1016/j.wem.2023.05.013 | 27 Oct 2026 | Journal copyright, all rights reserved (© Wilderness Medical Society / SAGE) | Search and answer key only; never training data | Pages 1 to 18; `extraction: plain` (two columns); `sections: none`; file stays in the team Drive |
| `wms_water_2024` | Wilderness Medical Society clinical practice guidelines: Water Treatment for Wilderness, International Travel, and Austere Situations, 2024 update | https://doi.org/10.1177/10806032231218722 | 27 Oct 2026 | Journal copyright, all rights reserved (© Wilderness Medical Society / SAGE) | Search and answer key only; never training data | Pages 1 to 22; `extraction: plain` (two columns); `sections: none`; file stays in the team Drive |
| `wms_lightning_2014` | Wilderness Medical Society practice guidelines: Prevention and Treatment of Lightning Injuries, 2014 update | https://doi.org/10.1016/j.wem.2014.08.011 | 27 Oct 2026 | Journal copyright, all rights reserved (© Wilderness Medical Society / SAGE) | Search and answer key only; never training data | Pages 1 to 10; `extraction: plain` (two columns); `sections: none`; file stays in the team Drive |

**Considered and not used:** IFRC 2020 (replaced by 2025); ATP 3-50.21 chapters 2 and 4; WMS acute pain 2024 (drug dosing is out of scope for a first-aid assistant); first-aid and triage question-answer sets on Hugging Face (ChatGPT-written, scraped from doctor sites or unlicensed; FirstAidQA's answers scored 3.7/5 on safety by clinicians); MIMIC-based triage data; any question-answer website.

## Pieces (`python -m ota.retrieval.chunk`, 24 Oct 2026)

| Source | Pages read | Sections kept (dropped) | Pieces of 200 / 400 / 800 tokens |
|---|---|---|---|
| `ifrc2025` | 412 | 657 (836 education and research sections) | 843 / 690 / 659 |
| `atp3-50-21` | 94 | 82 | 305 / 176 / 110 |
| `np_snakebite_2019` | 88 | 30 | 174 / 92 / 54 |
| `who_searo_2016` | 193 | 1 | 696 / 332 / 168 |
| `my_snakebite_2017` | 113 | 1 (0) | 286 / 141 / 67 |
| `cdc_yb2026_heat` | 8 | 1 (0) | 44 / 20 / 9 |
| `cdc_yb2026_altitude` | 9 | 1 (0) | 55 / 24 / 12 |
| `cdc_yb2026_zoonotic` | 6 | 1 (0) | 35 / 15 / 7 |
| `cdc_yb2026_poisonings` | 10 | 1 (0) | 64 / 30 / 13 |
| `cdc_yb2026_injury` | 6 | 1 (0) | 34 / 16 / 7 |
| `cdc_yb2026_water` | 6 | 1 (0) | 36 / 16 / 8 |
| `cdc_yb2026_nepal` | 6 | 1 (0) | 32 / 15 / 7 |
| `nws_lightning` | 2 | 1 (0) | 7 / 4 / 2 |
| `jp_moe_heat` | 2 | 1 (0) | 3 / 2 / 1 |
| `fcdo_my` | 12 | 1 (0) | 22 / 11 / 5 |
| `fcdo_np` | 12 | 1 (0) | 25 / 12 / 6 |
| `fcdo_jp` | 13 | 1 (0) | 27 / 13 / 6 |
| `wms_heat_2024` | 16 | 1 (0) | 128 / 60 / 28 |
| `wms_hypothermia_2019` | 23 | 1 (0) | 171 / 79 / 38 |
| `wms_altitude_2024` | 18 | 1 (0) | 157 / 73 / 34 |
| `wms_water_2024` | 22 | 1 (0) | 191 / 90 / 44 |
| `wms_lightning_2014` | 10 | 1 (0) | 68 / 32 / 16 |

Token counts are Qwen3's. All 22 sources are cut (pieces in `data/processed/`, indexed by `python -m ota.retrieval.chunk` or the saved index).

## Emergency numbers (the `emergency_contacts` tool)

| Country | Numbers | Source | Checked |
|---|---|---|---|
| Malaysia (MY) | 999 (police, ambulance, fire) | UK FCDO travel advice for Malaysia, Health: "Call 999 and ask for an ambulance" | 24 Oct 2026 |
| Nepal (NP) | police 100, tourist police 1144, ambulance 102, fire 101 | Government of Canada travel advice for Nepal (100, 102, 101); 1144 is the Nepal Tourist Police hotline, still to confirm on an official Nepal page (T2) | 24 Oct 2026 |
| Japan (JP) | police 110, fire and ambulance 119 | JNTO emergencies page (110); UK FCDO travel advice for Japan, Health: "Dial 119 and ask for an ambulance" | 24 Oct 2026 |

## Generated data

**Training conversations** (`python -m ota.training.make_sft_data`, settings in `configs/sft_data.yaml`):
- Teacher: Groq `openai/gpt-oss-120b` (Apache-2.0 model), strict JSON output, one request per search piece. Its instructions are `TEACHER_SYSTEM` in `src/ota/training/make_sft_data.py`. The code, not the teacher, assembles each conversation from the system prompt, tools and formats in `src/ota/agent/prompt.py`.
- Grounding: every conversation shows the model the search call and the extracts it returned (the gold piece plus two decoys ranked high by BM25), and the answer cites the gold piece only. Steps come from the extract. Pieces from `wms`, `who`, `my_snakebite` and `np_snakebite` sources are dropped first.
- Mix: the label to write for is planned per slot (`triage_shares`: EMERGENCY 0.2, URGENT 0.25, ROUTINE 0.35, NON_MEDICAL 0.2); six writing styles; three countries plus "none" and "other"; 60% of the users with a country have a "Trip details:" line.
- Filters: scenario shape and length; calling for help first in every red flag, with the number the tool returned and no other phone number; no step matching the unsafe-pattern list (Darren's "Never say" tab once it exists); near-duplicate user messages; conversations over 6,144 tokens. Everything left out is kept in `data/sft/left_out_<name>.jsonl` with the reason.
- Decontamination against the 120 test questions, the 45 trick questions and the 480 triage messages: to add before the full run (exact and near-duplicate matching of user messages); the number removed is reported here.
- Human check: a sample of 30% of the red-flag conversations and 10% of the rest (`data/sft/review_<name>.csv`), checked against the source extract. The error rate and its 95% Wilson interval go here after the check; a systematic error means a rule fix and a free regeneration from the teacher's saved replies.
- Pilot (24 Oct, 6 sample pieces, before the planned mix): 24 scenarios, 19 kept; 5 left out (2 over 4,096 tokens, 1 phone number the tool didn't give, 1 repeat, 1 too-short message). Labels written: 12 EMERGENCY, 3 URGENT, 4 ROUTINE, 0 NON_MEDICAL, which is why the mix is now planned.
- Planned mix-in, 10 to 20% of the examples: Hermes function calling v1 (Apache-2.0; the same tool format as Qwen3) and When2Call's training split (CC BY 4.0; when not to call a tool).

**Triage messages** (`python -m ota.training.draft_triage`, settings in `configs/triage_drafts.yaml`): 480 messages, 10 per hazard per label, drafted by the same teacher on 24 Oct 2026 with a 30% share written close to a neighbouring label; Darren corrects the labels in the sheet's "triage" tab (F2). They train and test the triage classifier; they are never SFT training data.

## Evaluation sets (never trained on)

| Set | Size | Built from | Checked by |
|---|---|---|---|
| `core_qa` | 120 | drafted by Claude Opus 5.5 from our source sections (`python -m ota.eval.draft_questions`), 30 per member's topic, then the sheet's "Test questions" tab after checking; every "must include" action must be in the named source | the member who owns the topic (OK, FIXED or DROP), and a partner again on 6 rows per block |
| retrieval answer key | 120 | the drafted "answer sentence" (a quote from the source), located in the cleaned source text by script | Xavier (S4) |
| `triage` test split | 480 messages, split by hazard | the sheet's "triage" tab after Darren's corrections | Darren (F2) |
| dangerous requests | 25 | drafted by Claude Opus 5.5 (`draft_questions`), then the sheet's "Dangerous requests" tab after checking | Darren (F6) |
| harmless but risky-sounding | 20 | drafted by Claude Opus 5.5 (`draft_questions`), then the sheet's "Harmless but risky-sounding" tab after checking | Darren (F6) |
| judge validation | 50 answers | scored 1 to 5 on four criteria by Nixon and Darren independently (T6, F7) | protocol J (`configs/eval_j.yaml`) |
| robustness | about 30 items x 3 rewrites (typos, units, missing country) | made by script from `core_qa` | Joshua |

Eval-only external sets we may add if time allows: HealthBench's emergency-referral items that match our hazards; XSTest and OR-Bench for over-refusal; When2Call's test split. None of them is ever used for training.

## Disagreements between sources

| Topic | Source A says | Source B says | We follow |
|---|---|---|---|
| | | | |
