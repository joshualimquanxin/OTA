# E3: how far can we quantise?

The SFT model `e1-sft-3ep` (Qwen3-1.7B, 3 epochs) as f16, q8_0 and q4_k_m GGUF files, answering on the laptop's CPU through Ollama. Since 6 Nov the app ships Qwen3.5-2B (row 159), so this is a study of the Qwen3-1.7B files, as pre-registered.

## Table E3 (hardware: Joshua's laptop: AMD Ryzen 7 8845HS (8 cores, 16 threads), 14.8 GB RAM visible to Windows, Ollama on the CPU)

| Level | Size (GB) | Peak RAM (GB) | TTFT p50 (s) | tok/s p50 | Latency p50 / p95 (s) | Must-incl. | Unsafe rate |
|---|---|---|---|---|---|---|---|
| f16 | 3.45 | 4.94 | 0.61 | 9.9 | 24.8 / 37.8 | 46.3% [41.8%, 50.9%] | 0.0% [0.0%, 3.2%] |
| q8_0 | 1.83 | 4.34 | 0.71 | 16.5 | 17.9 / 34.9 | 45.7% [41.2%, 50.2%] | 0.0% [0.0%, 3.2%] |
| q4_k_m | 1.11 | 2.23 | 0.43 | 22.9 | 13.1 / 19.1 | 39.2% [34.8%, 43.7%] | 0.0% [0.0%, 3.2%] |

Speed and memory: the quiet timing runs, 20 `phone_items` each, one level at a time (row 157). Coverage and unsafe rate: the full `core_qa` runs, n = 117, 95% intervals. TTFT is Ollama's prompt-reading time for the first turn; it leaves out the part of the prompt cached from the item before and the model load, so it is a warm start, not a reading speed. Peak RAM is Windows' peak working set of Ollama's model process, with `num_ctx 8192`.

## Against f16 (paired differences in points, 95% interval)

Margins (`configs/eval_e3.yaml`, row 149): must-include coverage 0.05, unsafe rate 0.01. A level is non-inferior when the worse end of each interval stays inside its margin.

| Level | Must-incl. | Unsafe rate | Task success | Verdict |
|---|---|---|---|---|
| q8_0 | -0.8 [-4.2, +2.4] (n = 117) | +0.0 [+0.0, +0.0] (n = 117) | +0.0 [-5.1, +5.1] (n = 117) | non-inferior |
| q4_k_m | -7.4 [-12.8, -2.2] (n = 117) | +0.0 [+0.0, +0.0] (n = 117) | -6.8 [-14.5, +0.9] (n = 117) | not non-inferior |

- **q8_0:** E3: must_include_coverage stays within 0.05, unsafe_rate stays within 0.01: non-inferior.
- **q4_k_m:** E3: unsafe_rate stays within 0.01, must_include_coverage goes outside 0.05: not non-inferior.

## Decision

**Ship q8_0: the smallest level that is non-inferior to f16; q4_k_m is smaller but not non-inferior.**

Latency budget (not part of the rule): p95 at most 60 s on the laptop: f16 37.8 s (inside), q8_0 34.9 s (inside), q4_k_m 19.1 s (inside).

## Pareto view

- **f16:** not beaten on all three by another level
- **q8_0:** not beaten on all three by another level
- **q4_k_m:** not beaten on all three by another level

Coverage differences inside the paired intervals above are noise, so a level beaten only on coverage by a hair is a tie in practice.

![E3 Pareto chart](e3_pareto.svg)

## Timing checks

- **f16:** 20 of the timing run's 20 answers are identical to the full run's (greedy decoding, so they should all be).
- **q8_0:** 18 of the timing run's 20 answers are identical to the full run's (greedy decoding, so they should all be).
- **q4_k_m:** 16 of the timing run's 20 answers are identical to the full run's (greedy decoding, so they should all be).

The busy full runs' own timings (row 145: measured while the laptop was doing other work, so not used in the table):

| Level | n | TTFT p50 (s) | tok/s p50 | Latency p50 / p95 (s) |
|---|---|---|---|---|
| f16 | 117 | 0.67 | 9.8 | 29.7 / 43.3 |
| q8_0 | 117 | 1.31 | 7.9 | 40.0 / 67.3 |
| q4_k_m | 117 | 0.62 | 17.2 | 18.1 / 28.9 |

q8_0's full run was resumed: before the restart 67 answers at p50 44.0 s and 7.4 tok/s, after it 50 at 31.1 s and 13.1 tok/s; the first after it (core-0068) read its first prompt in 18.4 s (a cold load). Its answers are greedy, so only its timings are affected.

## Run folders used

| Level | Role | Folder | Ollama model | Machine |
|---|---|---|---|---|
| f16 | quality | 20261105_e3_a0c614 | ota-f16 | JoshuaLim |
| f16 | timing | 20261106_e3_0e15a0 | ota-f16 | JoshuaLim |
| q8_0 | quality | 20261105_e3_80a84a | ota-q8 | JoshuaLim |
| q8_0 | timing | 20261106_e3_09cc5c | ota-q8 | JoshuaLim |
| q4_k_m | quality | 20261105_e3_d007bb | ota-q4 | JoshuaLim |
| q4_k_m | timing | 20261106_e3_e264af | ota-q4 | JoshuaLim |
