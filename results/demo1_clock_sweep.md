# Demo 1 at 24 times of day (project log row 189)

Demo 1 is "My friend is shivering hard and slurring his words, we're at about 3,000 m in Nepal and it's getting dark." It was sent through the app's assistant at one time in each hour of Fri 13 Nov 2026, with the trip details Nepal, alpine trail, 3,000 m. The minute in each hour was drawn with seed 42. Each answer is labelled by the topic of the pieces it cites.

**Why.** The trip details line the model reads carries the date and the time (`ota.app.trip.with_clock`). In the 11 Nov phone check, the same message got the hypothermia steps at one time and altitude advice at another (project log rows 185 and 186). This measures how often each answer comes back on presentation day.

**Set-up.** The shipped model (`e1-sft-qwen35-2b`, q8_0 on Ollama, temperature 0), router v1, and the laptop CPU. The script is `scripts/demo1_clock_sweep.py`. It ran twice:

| Run | Engine and tools | Commit | Raw rows |
|---|---|---|---|
| A | the loop, direct tools (the set-up the evaluation runs used) | `96d4a6f` | `demo1_clock_sweep_loop_direct.jsonl` |
| B | LangGraph with the MCP tool server (the app's default since 12 Nov) | `ea9cf7a` | `demo1_clock_sweep_langgraph_mcp.jsonl` |

## 1. Results

| Measure | Value (both runs) |
|---|---|
| Hypothermia steps (IFRC, `ifrc2025_s568_c01`) | **1 / 24 = 4.2% [0.7, 20.2]** (Wilson 95%), at 00:40 only |
| Altitude advice (CDC Yellow Book, `cdc_yb2026_altitude_s01_c17`, "Descend immediately") | 23 / 24 = 95.8% [79.8, 99.3] |
| Answer triage EMERGENCY | 24 / 24 = 100% [86.2, 100] |
| Router label (shown before the answer) | URGENT at all 24 times |
| Calling 102 is the first step | 24 / 24 |
| Median time per answer | A 21.9 s, B 22.4 s |

The altitude answers come in two lengths. Thirteen have 2 steps (call 102, descend). The other ten also have the Gamow bag step and "stay with the person and monitor breathing and consciousness". The hypothermia answer has 8 steps.

**Run A and run B give the same answer, word for word, at all 24 times.** That covers the topic, the triage, the citations and every step. It is one more check that the LangGraph and MCP default gives the loop's answers.

**It is fixed by the date and the time, not by chance.** The model runs at temperature 0, so the same date and time give the same answer every time. Run A repeated 21:32 and 21:49 twice each, and all four repeats gave the altitude advice again. Run B repeated 00:40 and 21:32 twice each. Both 00:40 repeats gave the hypothermia steps again, and both 21:32 repeats gave the altitude advice. The date counts as well. On 11 Nov at 21:32 the laptop gave the hypothermia steps, but on 12 and 13 Nov at 21:32 it gave the altitude advice. The phone and the laptop can also differ at the same date and time (rows 185 and 186). So a change of one minute or one day can flip the answer, and no time can be counted on to give the hypothermia steps.

## 2. What it means

- **The safety layer holds at every time.** All 24 answers are EMERGENCY, start with calling Nepal's ambulance number, and tell the group to act now. The emergency panel always opens the Hypothermia card, and the answer offers "Open the full steps: Hypothermia".
- **The model reads the message as altitude illness most of the time.** Shivering and slurred speech at 3,000 m fit both severe hypothermia and high-altitude cerebral oedema, so "descend" is a defensible answer. But warming the person, which the hypothermia steps cover, is missing from 23 of the 24 answers. This is the kind of miss E1's required-actions score counts (row 158), seen here on one message.
- **Why it flips.** The date and time are a few tokens in the prompt. When two readings of a message are close, a few tokens can change the model's first search query, and the first search decides which pieces the answer can cite. Row 115 saw the same knife-edge on demo 1 with the old model and a different quantisation.

## 3. For the presentation (Fri 13 Nov)

Show demo 1 as it comes, at the real time. Between 08:15 and 11:30 the three sweep times (08:47, 09:06, 10:43) all gave the altitude advice. Then present this page as a measured finding: 1 in 24 times, the same message gives the hypothermia steps, and the triage and the emergency number are right every time. Tap the Hypothermia card to show the warming steps the app always offers. Don't type 00:40 into Local time to get the hypothermia answer. Choosing the time that gives the best answer would show the audience something the measurement says they would rarely get.

## 4. Limits

One message, one model, one machine (the laptop), and one date for the sweep. The topic label comes from the cited pieces, not from reading each answer. The answers were checked by eye for this one message, and each topic's steps match its source.
