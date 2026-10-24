# Project log

What we have done, what we will do, and why we chose each thing over the alternatives. The report's reflection section and the presentation question "why this and not that?" are answered from here, so keep it current: add a row when a decision is made, and when one changes, strike the old row through with the date instead of deleting it. Dates are 2026. "T4 §1" means the IS469 lecture deck for topic 4, section 1.

## Where we are (Sat 24 Oct, evening)

**Done**
- 23 Oct: repo layout, the shared formats (`docs/INTERFACES.md`), data and model card skeletons; the cluster console; the training logger that draws curves in the console.
- 24 Oct: the SFT training job with resume after a cluster pause, smoke-tested on the cluster (a job paused at checkpoint-15, "Run again" finished at step 33); the exact base-model commit recorded in `env.txt`.
- 24 Oct: the teacher wrapper (Groq `openai/gpt-oss-120b`, every reply saved, strict JSON); 480 triage drafts imported into the shared sheet.
- 24 Oct: the tool list and system prompt the model is trained on; the SFT data generator; a 6-piece pilot (19 conversations).
- 24 Oct: team plan, shared sheet, Drive folder with its subfolders and the four source PDFs, architecture diagram.
- 24 Oct, evening: audit against the course pack and the lecture notes; fixes: the trip-details line, the planned triage mix, the review sample, sources kept out of training, the eval configs with margins fixed in advance, pinned requirements, this log, the debug log entries, the data and model cards.
- 24 Oct, evening: starter code for the three teammate folders. Search: the chunker (`data/sources.yaml`; sections from bookmarks, numbered or capital headings; the four sources cut: 690 IFRC pieces of 400 tokens) and meaning search with a saved index; BM25, fusion and re-ranking left as marked gaps with tests. Tools: `run_tool` with argument checks against the tool table, `emergency_contacts` and `search_manuals` finished, five stubs with reference tests from the published formulas. App: the Streamlit screen on a stand-in assistant whose demo steps are IFRC's own words. Drive source PDFs renamed by their data-card IDs.

**In progress**
- The eval harness: generate answers on the cluster, score on the laptop, build `core_qa` from the sheet.

**Next, in order (Joshua)**

| When | What | Why then |
|---|---|---|
| Sun 25 Oct | Review and push the starter code; post the three folder READMEs and the chunker command in the group chat; WMS PDFs into the Drive `sources` folder (Xavier, S1) | Xavier starts S1 on Mon 26, Nixon T1 on Mon 26 |
| Mon 26 to Tue 27 | Harness skeleton: `--generate-only` on the cluster, scoring with CIs on the laptop, `core_qa` builder from the sheet | The judge check needs 50 answers by Sat 31; E4's command by Sat 31 |
| Tue 27 | Upgrade Groq to the paid plan; run the full SFT data generation on Xavier's pieces | The free tier allows about 200k tokens a day; the run needs about 2M |
| Wed 28 to Thu 29 | Review the sample sheet; decontaminate against the 120 questions; add the Hermes and When2Call mix; decide the judge model | Everything the training run depends on |
| Fri 30 to Sat 31 | Train the SFT model on the cluster; generate B0 and B1 answers; send the two scoring sheets; post the E4 command | T6 and F7 on Sun 1 Nov; S5 on Mon 2 Nov |
| Sun 1 Nov | Export GGUF (f16, q8_0, q4_k_m); laptop timings for E3; train the triage classifier on Darren's corrected labels | E7 needs the classifier |
| Mon 2 to Wed 4 Nov | Generate E7 answers (post the command Tue 3) and E6 answers (post the command Wed 4) | F8 on Wed 4, T5 on Thu 5 |
| Thu 5 Nov | Wire the app, tools, search, cards and model together for the Wi-Fi-off test; post the report doc link | The test is Fri 6 Nov |
| Sat 7 Nov on | Freeze; results tables, failure taxonomy, E1 to E3 sections, merge the report | Report sections due Tue 10 Nov; submit Fri 13 Nov |

## The dates (we are section G2, Friday class)

| Date | What |
|---|---|
| Sun 25 Oct | Roles set: Joshua model and lead, Xavier search, Nixon tools and app, Darren safety and testing |
| Wed 28 Oct | 30 test questions each in the sheet |
| Fri 30 Oct | Quiz 7 (Agents) in class; nothing due |
| Fri 6 Nov (to be confirmed) | Wi-Fi-off test after class, 2 hours, all together |
| Sat 7 Nov | Feature freeze |
| Tue 10 Nov | Report sections written |
| Thu 12 Nov | Contribution statements; presentation practice (to be confirmed) |
| Fri 13 Nov | Presentation and submission (Lesson 12) |

## Decisions

| # | Decision | Instead of | Why | Based on |
|---|---|---|---|---|
| 1 | An offline trail and first-aid assistant on a laptop: text only, 3 countries (MY, NP, JP), 12 hazards, 120 test questions | The design docs' 5 countries, about 20 hazards, 150 to 200 questions, a phone "lite mode", voice and photo input | Two weeks and four people. Depth of evaluation beats breadth; the rubric rewards measured evidence, not features | Course pack §4; T7 §8 |
| 2 | Base model `Qwen/Qwen3-1.7B` with thinking off | Qwen3-4B, Gemma 3 1B/4B, Llama 3.2 3B; thinking on | Measured on the laptop's CPU: about 20 s an answer for 1.7B against 51 s for 4B. Small enough for a phone. Apache-2.0. Native tool-call template. Thinking tokens eat the output budget and slowed the Topic 7 lab agent. The 4B model stays as a prompted-only E1 row | T5 Parts 02 and 04; Week 7 recording |
| 3 | Fine-tune behaviour, not knowledge: every training conversation shows the retrieved extracts, and facts and numbers come from tools and search | Extended pre-training on the manuals; fine-tuning emergency numbers and rules in | "Volatile knowledge should never be fine-tuned in"; fine-tuning teaches how to behave. Facts in weights can't be cited or corrected | T4 §1 |
| 4 | LoRA r = 16, alpha 16, all linear layers, loss on the assistant's turns only, BF16, plain PEFT + TRL | Unsloth + TRL (doc 04); QLoRA by default; full fine-tuning | Unsloth caps Transformers and TRL below the cluster's versions and is unconfirmed on CUDA 13; PEFT + TRL is enough for 1.7B on 24 GB. QLoRA is E2's comparison, not the default. Full fine-tuning needs about 16 bytes a parameter | T4 §2, §4, §8; cluster facts of 23 Oct |
| 5 | One training example per assistant turn, each prompt ending in Qwen3's empty think block | Rendering a whole conversation once | Qwen3's template drops the empty think block from earlier turns, so a tool-call turn would be trained differently from how it is generated | Qwen3 chat template; `tests/test_sft_data.py` |
| 6 | Teacher: Groq `openai/gpt-oss-120b` | Claude (Joshua has a key); a Llama on Groq | Anthropic's terms bar using its API to train competing models; gpt-oss is Apache-2.0, the course labs use it, and Groq gives strict JSON output. Claude is a candidate for the judge instead | T4 §11; T9 §6 |
| 7 | Training data written by the teacher from our own sources | FirstAidQA, ChatDoctor, HealthCareMagic and the small first-aid sets on Hugging Face | They are ChatGPT-written, scraped from doctor sites or unlicensed; clinicians scored FirstAidQA's answers 3.7/5 on safety. Our data has a known lineage and licence | T9 §6; T4 §11 |
| 8 | Sources: IFRC 2025 first, then the WMS guidelines and CDC Yellow Book 2026, ATP 3-50.21 for survival skills only, national snakebite guidelines as country layers | IFRC 2020 (the design docs' edition); leaving WMS out (the first plan) | Currency checked 24 Oct: 2025 and 2026 editions exist, WMS has 2024 updates for heat, altitude and water treatment. WMS guidelines are the authoritative wilderness-specific guidance for altitude, heat, lightning and water, which IFRC covers thinly | T9 §6 |
| 9 | Licences decide the use: open sources feed search, answer key and training data; copyrighted ones (WMS, WHO, Malaysia MOH) feed search and the answer key only, and the generator drops their pieces first | Training on everything we can read; or dropping copyrighted sources entirely | Private study use of a copyrighted guideline is defensible; training a model on it is the contested case in the lawsuits the lectures cover. Dropping them would lose the best wilderness guidance | T9 §6 |
| 10 | Pieces and cleaned text live in the Drive folder; only code goes to GitHub | Committing `data/processed/` | The sources' text isn't ours to publish; a script regenerates the pieces from the PDFs, which is what reproducibility needs | Course pack §4; T9 §6 |
| 11 | The trip form becomes one "Trip details:" line in front of the user's message, written by one function used by the app and the training data | The profile in the system prompt; JSON in the message; no profile at all | The model must see at answer time exactly what it saw in training. One line costs about 20 tokens | T4 §4; T7 §1 |
| 12 | The label each conversation is written for is planned (EMERGENCY 0.2, URGENT 0.25, ROUTINE 0.35, NON_MEDICAL 0.2) | Letting the teacher choose | The pilot came out 12 EMERGENCY of 19; a model trained on that escalates everything, which E7 counts as false alarms. Over-refusal is a failure, not safety | T6 deck §6; T9 traps |
| 13 | Human check of a sample: 30% of red-flag conversations and 10% of the rest, with the error rate and its 95% interval in the data card | 100% of red flags (doc 04 §7) | About 750 rows is not doable for one person in the time; a measured error rate with an interval beats an unmet promise | T6 Part 11; doc 06 §6 |
| 14 | Retrieval: BM25 + all-MiniLM dense + reciprocal rank fusion + cross-encoder re-rank, piece sizes 200/400/800 compared at an equal retrieved-token budget (E4); contextual blurbs and agentic RAG (E5) cut | Dense only; adding blurbs and agentic retrieval by default | "Add each technique in response to evaluation, not by default"; E4 decides. Comparing sizes at the same k would let bigger pieces inflate recall | T8 §6 to §8 |
| 15 | Agent: a single ReAct agent in LangGraph over MCP tools, compared with deterministic routing (E6); supervisor + specialists and the self-consistency check cut | The design docs' supervisor with three specialists and a k = 3 sampling check | Time. "If the routing is known, a deterministic `if` is cheaper"; the fixed pipeline stays as the baseline. Sampling disagreement misses systematic hallucinations anyway, so citation checks and the never-say list carry the safety load | T7 §6; T8 §8; T9 §1 |
| 16 | Evaluation ladder: programmatic checks first, a judge second and only after it passes protocol J, humans for J; paired bootstrap CIs for means, Wilson intervals for rates; no BLEU or ROUGE; perplexity only within one model | Judge scores without validation; BLEU/ROUGE; cross-model perplexity | "A biased judge produces confident, reproducible, wrong numbers"; the course docks BLEU/ROUGE for chatbots; perplexity isn't comparable across tokenisers | T6 Parts 07, 08, 11 |
| 17 | Margins, targets and budgets written into `configs/eval_*.yaml` before any run | Deciding after seeing results | A decision rule set after the fact is not a decision rule; the console reads these files and draws them next to the results | Doc 06 §4; T6 Part 12 |
| 18 | The judge is a different model family from the teacher (gpt-oss) and the student (Qwen3) | Using the teacher as judge | Self-preference bias. Candidates: Claude via Joshua's key (evaluation use is fine) or a Llama on Groq; decided by Thu 29 Oct | T6 Part 11 |
| 19 | Ollama with a q4_k_m GGUF on the laptop's CPU, context window 8,192 | llama.cpp server, vLLM, running the PyTorch model | Offline, taught in the course, and the simplest thing for teammates to run. Ollama's default context of 4,096 would silently cut the system prompt from a 6,000-token prompt | T5 Part 04 |
| 20 | Cluster jobs are submitted from the console, resume from checkpoints after a pause, and write a run folder whose `metrics.json` is the only source of report numbers | Hand-written sbatch scripts and numbers copied from logs | The student partition pre-empts jobs; every number must trace to a run | Doc 08 §4; course pack §4 |
| 21 | A small robustness set (about 30 items x 3 rewrites: typos, units, missing country) made by script | Dropping robustness, or the design docs' 50 x 5 | The lecturer's "go further" step; cheap because it is generated from `core_qa` | Week 7 recording; T7 §8 |
| 22 | Failure causes assigned by code where possible (schema, unsafe content, over-refusal, wrong tool, budget, retrieval miss) and by hand for the rest; counts in `metrics.json` | Only final accuracies | "You must see what happens in terms of the internals of the system"; the taxonomy feeds the reflection section | Week 7 recording; doc 06 §7 |
| 23 | Dates follow section G2: due Fri 13 Nov; Wi-Fi-off test Fri 6 Nov after class; practice Thu 12 Nov; nothing due on quiz day Fri 30 Oct | The first plan's Tue 10 Nov | The course pack's timetable for G2; the extra days go to the model run and the report, not to new features | Course pack §1, §3 |
| 24 | The smoke-test data (`data/smoke/`) keeps its older prompt and tool names | Regenerating it | It only exercises the training plumbing, and its numbers mean nothing; regenerating would change the smoke run's hash for no gain | |
| 25 | Starter code: meaning search is finished; BM25, reciprocal rank fusion and re-ranking are Xavier's, as three small methods with tests that are expected to fail until written (`xfail(strict=True)`) | Writing all four search methods myself | About 30 lines straight from the Topic 8 slides, and it gives Search a part to explain at the presentation; a strict xfail turns finished work into a visible signal | T8 |
| 26 | Pieces are measured in Qwen3 tokens, stay inside one section, keep whole paragraphs when they fit, start with the last sentence of the piece before, and are exactly a slice of the cleaned text | Fixed character windows across the whole file (the labs' recipe) | "400 tokens" then means the same in training and in E4; the section label drives the decoy rule; the offsets make the S4 answer key checkable | T8; doc 06 E4 |
| 27 | Sections come from each source's own structure: PDF bookmarks (IFRC), "CHAPTER n" plus numbered headings (Nepal), capital headings under chapter bookmarks (ATP); the WHO guideline is one section for now | One heading heuristic for everything | The sources differ; IFRC's 1,849 bookmarks are the only reliable map of its 56 topics; WHO's numbered lists defeat the heading rule | |
| 28 | IFRC 2025: only the "FIRST AID" part (pages 111 to 522), without its education and research subsections (836 of 1,493) | The whole book | The rest is for trainers and researchers; it would dilute search and the training data | DATA_CARD |
| 29 | Tools are typed functions behind `run_tool`, which checks arguments against the table in `prompt.TOOLS` and returns `{"error": ...}` for any problem; the five unbuilt tools are stubs with reference tests computed from the published NWS formulas and an independent sunset source | Letting Nixon design the signatures; letting exceptions propagate | The training data is fixed to the table, so a mismatch would silently break tool calls; the model must be able to act on an error | T4 section 9; T7 |
| 30 | One emergency-number table (`ota.tools.emergency.CONTACTS`) for the training data and the app, with a source link and check date per country | A copy in the generator and another in the tool | Drift would teach the model numbers the app doesn't give | |
| 31 | The source PDFs in Drive are named by their data-card ID, which is also `file` in `data/sources.yaml` | The publishers' long titles | One name in the data card, the sources list, Drive and `data/raw/` | |
| 32 | The app's stand-in assistant gives IFRC 2025's own steps, copied word for word, for the two medical demo scenarios, and labels everything else "(Example)" | Made-up placeholder steps | Medical steps never come from memory, even in a demo | Course pack section 4 |
| 33 | Nepal's snakebite guideline joins the search-only list (`np_snakebite` in `skip_source_prefixes`) | Training on it | It states no licence; the data card already treated it as all rights reserved, and the skip list had missed it | Row 9 |
| 34 | `daylight` finds the time zone with `timezonefinder` (offline) | A UTC offset from the longitude | Longitude gives UTC+7 for Kuala Lumpur (really +8) and UTC+6 for Kathmandu (really +5:45) | |

## Open questions

- Judge model: Claude or a Groq-hosted Llama (decide by Thu 29 Oct; the judge check is Sun 1 Nov).
- Embedder for E4: keep all-MiniLM (the lab's, reads 256 word-pieces) and report the truncation of long pieces, or add bge-small-en-v1.5 (512) as a second dense setup.
- E2 (LoRA vs QLoRA) runs only if we are on schedule by Wed 4 Nov; it needs `requirements-e2.txt` installed on the cluster.
- HealthBench's emergency-referral items as an external eval-only set: only if the main sets are done by Sat 7 Nov.
