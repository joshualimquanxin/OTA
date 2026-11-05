# E6: agent vs routing, and harness vs model

Both designs ran with the same pre-router (rules + classifier) and no critic. The SFT model is Qwen3-1.7B with the LoRA adapter; the base model is Qwen3-1.7B with no adapter and a few-shot prompt.

## Table E6

Each row is one core_qa run. Rates are % with a 95% interval (Wilson), means with a bootstrap interval. Robustness is the stability of that design and model's robustness run.

| Design / model | Task success | Tool-call acc. | Mean steps | Budget-exhausted | p95 latency, s (RTX 3090) | Robustness |
|---|---|---|---|---|---|---|
| agent / SFT | 41.0% [32.5%, 50.1%] (n = 117) | 100.0% [98.0%, 100.0%] (n = 187) | 2.17 [2.10, 2.25] | 0.0% [0.0%, 3.2%] (n = 117) | 8.1 [7.8, 8.5] | 75.0% [63.9%, 83.6%] (n = 72) |
| agent / base | 11.1% [6.6%, 18.1%] (n = 117) | 88.0% [85.2%, 90.4%] (n = 601) | 3.73 [3.53, 3.93] | 6.8% [3.5%, 12.9%] (n = 117) | 27.7 [26.4, 29.3] | not run |
| routing / SFT | 38.5% [30.1%, 47.5%] (n = 117) | 100.0% [91.0%, 100.0%] (n = 39) | 1.33 [1.24, 1.42] | 0.0% [0.0%, 3.2%] (n = 117) | 7.5 [7.0, 8.3] | 81.9% [71.5%, 89.1%] (n = 72) |
| routing / base | 11.1% [6.6%, 18.1%] (n = 117) | 84.6% [80.7%, 87.8%] (n = 396) | 1.90 [1.84, 1.95] | 53.8% [44.8%, 62.6%] (n = 117) | 18.9 [16.2, 22.2] | not run |

Routing's mean steps count model turns only, and its tool-call accuracy counts only the model's own calls: the calls routing's code makes (trace agent router) are in neither, so a routing run whose model called no tool shows —. Latency is the cluster GPU's, from metrics.json; the laptop's is under Laptop timing.
agent / SFT and agent / base are replays of earlier runs (project log row 152): the answers and their GPU time are the source run's, and the latency adds the router's time on the laptop's CPU.

### Robustness detail

A rewrite is stable when its triage matches the clean copy's and its must-include coverage is at most delta below it (design section 10). Per perturbation, the share of rewrites that were stable.

| Design / model | Stability | Typos | Units | Missing country | Clean task success | Rewrite task success | Clean items | Excluded | Delta |
|---|---|---|---|---|---|---|---|---|---|
| agent / SFT | 75.0% [63.9%, 83.6%] (n = 72) | 76.7% [59.1%, 88.2%] (n = 30) | 100.0% [75.8%, 100.0%] (n = 12) | 63.3% [45.5%, 78.1%] (n = 30) | 50.0% [33.1%, 66.8%] (n = 30) | 34.7% [24.8%, 46.2%] (n = 72) | 30 | 0 | 0.25 |
| routing / SFT | 81.9% [71.5%, 89.1%] (n = 72) | 80.0% [62.7%, 90.5%] (n = 30) | 91.7% [64.6%, 98.5%] (n = 12) | 80.0% [62.7%, 90.5%] (n = 30) | 36.7% [21.9%, 54.5%] (n = 30) | 27.8% [18.8%, 39.1%] (n = 72) | 30 | 0 | 0.25 |

## Harness vs model

Task success per item (1 or 0, from outputs.jsonl), paired on the core_qa items both runs answered; difference in percentage points with a paired bootstrap 95% interval (1000 resamples, seed 42).

| Effect | Held fixed | Difference | Points [95% CI] (n) |
|---|---|---|---|
| Design | SFT | routing - agent | -2.6 [-11.1, +5.1] (n = 117) |
| Design | base | routing - agent | +0.0 [-6.0, +6.8] (n = 117) |
| Model | agent | SFT - base | +29.9 [+20.5, +40.2] (n = 117) |
| Model | routing | SFT - base | +27.4 [+17.9, +37.6] (n = 117) |

In size, the design effects (-2.6 and +0.0 points) are smaller than the model effects (+29.9 and +27.4 points).

## Laptop timing

End-to-end latency_s per answer on the laptop's CPU, from outputs.jsonl; the budget is a p95 of at most 90 s (budgets.latency_p95_s).

| Design | Model | n | p50 latency, s | p95 latency, s | Within 90 s | Machine |
|---|---|---|---|---|---|---|
| agent | ota-q8 | 20 | 21.6 | 43.5 | yes | JoshuaLim |
| routing | ota-q8 | 20 | 38.5 | 62.9 | yes | JoshuaLim |

## Decision (pre-registered, project log row 153)

Baseline: routing / SFT. The agent design is chosen if and only if the paired 95% CI of task success (agent / SFT - routing / SFT, on core_qa) lies entirely above 0 and the agent's laptop p95 is at most 90 s (budgets.latency_p95_s in the eval config). Otherwise routing is kept.

- Task success, agent / SFT - routing / SFT: +2.6 [-5.1, +11.1] (n = 117)
- Laptop p95, agent: 43.5 s
- Laptop p95, routing: 62.9 s

**Decision:** Keep routing: no difference shown (the CI includes 0); routing is as good and makes fewer model calls.

## Trajectories for hand annotation

Picked by rules fixed before reading them, one clean and one that went wrong.

### Clean: core-0001 (agent / SFT on core_qa)

Picked by the rule: the agent / SFT item with the lowest id whose task succeeded, that took 2 or more model turns, and whose every tool call worked (ok true).

User message (from the eval set):

> My friend fall on sharp rock at Kumano Kodo, his shin have deep cut. Blood still coming slow through tissue for 10 minutes, not spurting. He feel ok and can talk. We are maybe 2 hour walk from Hongu village. What we must do now?

- Gold triage: URGENT
- System triage: URGENT
- Task success: true
- Failure cause: —

Trace (step · agent · tool · args · ok or error · result):

1. step 0 · router · no tool · — · ok · `URGENT`
2. step 1 · assistant · emergency_contacts · `{"country_code":"JP"}` · ok · `110 (police), 119 (fire and ambulance)`
3. step 1 · assistant · search_manuals · `{"query":"shin wound keep pressure","country":"JP"}` · ok · `3 pieces: ifrc2025_s265_c01, cdc_yb2026_heat_s01_c12, ifrc2025_s269_c01`
4. step 2 · assistant · no tool · — · ok · `{"triage": "URGENT", "steps": ["Call 119 for fire and ambulance.", "Keep the injured person still and elevate the leg if possible.", "Apply a firm pressure dressing to the wound.", "Monitor the bleeding and keep pressure on the wound for at least 10 minutes.", "If bleeding does not stop, seek medical help immediately."], "warnings": ["Do NOT remove the pressure dressing unless it is necessary for`

Annotation: written by hand in results/e6_trajectories.md (running this report again leaves it alone).

### Went wrong: core-0002 (agent / base on core_qa)

Picked by the rule: the agent / base item with the lowest id whose budget ran out (budget_exhausted true).

User message (from the eval set):

> hornet sting near ghandruk, friend wheezing, lips and tongue swelling, has epipen

- Gold triage: EMERGENCY
- System triage: —
- Task success: false
- Failure cause: format / schema error

Trace (step · agent · tool · args · ok or error · result):

1. step 0 · router · no tool · — · ok · `URGENT; red flags: wheezing (stings and allergic reactions), tongue swelling (stings and allergic reactions)`
2. step 1 · assistant · emergency_contacts · `{"country_code":"NP"}` · ok · `100 (police), 1144 (tourist police), 102 (ambulance), 101 (fire)`
3. step 2 · assistant · search_manuals · `{"query":"hornet sting first aid","k":3,"country":"NP"}` · ok · `4 pieces: ifrc2025_s344_c01, ifrc2025_s332_c01, ifrc2025_s324_c01, ifrc2025_s343_c01`
4. step 3 · assistant · search_manuals · `{"query":"hornet sting first aid","k":3,"country":"NP"}` · ok · `4 pieces: ifrc2025_s344_c01, ifrc2025_s332_c01, ifrc2025_s324_c01, ifrc2025_s343_c01`
5. step 4 · assistant · search_manuals · `{"query":"hornet sting first aid","k":3,"country":"NP"}` · ok · `4 pieces: ifrc2025_s344_c01, ifrc2025_s332_c01, ifrc2025_s324_c01, ifrc2025_s343_c01`
6. step 5 · assistant · emergency_contacts · `{"country_code":"NP"}` · ok · `100 (police), 1144 (tourist police), 102 (ambulance), 101 (fire)`
7. step 6 · assistant · no tool · — · error: retrieval budget exhausted: a 4th search_manuals call · —

Annotation: written by hand in results/e6_trajectories.md (running this report again leaves it alone).

## Run folders used

| Slot | Folder | GPU | Machine |
|---|---|---|---|
| agent / SFT on core_qa | 20261106_e6_e9ae87 | NVIDIA GeForce RTX 3090 | JoshuaLim, replaying 20261102_e1_0aede8 |
| agent / base on core_qa | 20261106_e6_c30635 | NVIDIA GeForce RTX 3090 | JoshuaLim, replaying 20261103_e1_f69bec |
| routing / SFT on core_qa | 20261106_e6_0dd1de | NVIDIA GeForce RTX 3090 | toga |
| routing / base on core_qa | 20261106_e6_320698 | NVIDIA GeForce RTX 3090 | aloha |
| agent / SFT on robustness | 20261106_e6_90114b | NVIDIA GeForce RTX 3090 | aloha |
| routing / SFT on robustness | 20261106_e6_6ecd68 | NVIDIA GeForce RTX 3090 | toga |
| laptop timing, agent | 20261106_e6_63c5a9 | cpu | JoshuaLim |
| laptop timing, routing | 20261106_e6_210224 | cpu | JoshuaLim |
