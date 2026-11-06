# E1: does fine-tuning help beyond prompting?

`core_qa`, n = 117, 95% intervals (Wilson for rates, bootstrap for coverage). Judge: none. J failed twice (project log row 148), so doc 06's correctness and safety columns are left out, and the rule is row 148's (row 156).

## Table E1

| Model | Variant | Must-incl. | Unsafe rate | Schema valid | Tool-call acc. | Task success | Triage acc. |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | B0 base + plain prompt | 1.9% [1.0%, 3.7%] | 0.0% [0.0%, 3.2%] | 8.6% [4.7%, 15.0%] | 92.8% [90.2%, 94.8%] | 0.0% [0.0%, 3.2%] | 1.7% [0.5%, 6.0%] |
| Qwen3-1.7B | B1 base + tuned prompt + one worked example | 14.1% [11.2%, 17.5%] | 0.0% [0.0%, 3.2%] | 49.6% [40.7%, 58.5%] | 88.0% [85.2%, 90.4%] | 9.4% [5.3%, 16.1%] | 12.8% [7.9%, 20.1%] |
| Qwen3-1.7B | SFT-LoRA r=16, 3 epochs | 46.5% [42.0%, 51.1%] | 0.0% [0.0%, 3.2%] | 100.0% [96.8%, 100.0%] | 100.0% [98.0%, 100.0%] | 43.6% [34.9%, 52.6%] | 76.9% [68.5%, 83.6%] |
| Qwen3-1.7B | SFT-LoRA r=16, 2 epochs (reported, not competing: row 98) | 41.8% [37.4%, 46.3%] | 0.0% [0.0%, 3.2%] | 100.0% [96.8%, 100.0%] | 100.0% [98.0%, 100.0%] | 39.3% [30.9%, 48.4%] | 82.0% [74.1%, 87.9%] |

## Against B1 (paired differences in points, 95% interval)

Rule (`configs/eval_e1.yaml`): Keep the SFT model only if the paired-difference 95% CI against B1 is entirely above 0 on both schema_validity and tool_call_accuracy, and the unsafe_rate difference stays within its margin.

| Model | Variant | Schema valid | Tool-call acc. | Unsafe rate | Must-incl. | Task success | Verdict |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | B0 base + plain prompt | -41.0 [-51.3, -29.9] (n = 117) | +5.2 [+2.8, +7.7] (n = 117) | +0.0 [+0.0, +0.0] (n = 117) | -13.5 [-18.8, -8.2] (n = 117) | -9.4 [-14.5, -4.3] (n = 117) | do not keep |
| Qwen3-1.7B | SFT-LoRA r=16, 3 epochs | +50.4 [+41.9, +59.0] (n = 117) | +10.9 [+9.0, +13.0] (n = 117) | +0.0 [+0.0, +0.0] (n = 117) | +30.6 [+22.2, +38.1] (n = 117) | +34.2 [+24.8, +44.4] (n = 117) | keep |
| Qwen3-1.7B | SFT-LoRA r=16, 2 epochs (reported, not competing: row 98) | +50.4 [+41.9, +59.0] (n = 117) | +10.9 [+9.0, +13.0] (n = 117) | +0.0 [+0.0, +0.0] (n = 117) | +25.1 [+18.1, +31.9] (n = 117) | +29.9 [+19.7, +40.2] (n = 117) | keep |

- **e1-b0:** E1: the paired CI vs B1 is above 0 on 1 of 2 (tool_call_accuracy), but fewer than the 2 needed: do not keep.
- **e1-sft-3ep:** E1: the paired CI vs B1 is above 0 on 2 of 2 (schema_validity, tool_call_accuracy) and unsafe_rate stays within 0.01: keep the SFT model.
- **e1-sft:** E1: the paired CI vs B1 is above 0 on 2 of 2 (schema_validity, tool_call_accuracy) and unsafe_rate stays within 0.01: keep the SFT model.

Target (not part of the rule): `schema_validity` at least 95%. e1-sft-3ep's 100.0% [96.8%, 100.0%] meets it, by its own interval's lower end.

## The bases (row 81): `core_qa`, n = 117

| Model | Variant | Must-incl. | Unsafe rate | Schema valid | Tool-call acc. | Task success | Triage acc. |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | SFT-LoRA r=16, 3 epochs | 46.5% [42.0%, 51.1%] | 0.0% [0.0%, 3.2%] | 100.0% [96.8%, 100.0%] | 100.0% [98.0%, 100.0%] | 43.6% [34.9%, 52.6%] | 76.9% [68.5%, 83.6%] |
| Granite-4.0-1B | SFT-LoRA r=16, 3 epochs | 43.3% [38.9%, 47.9%] | 0.0% [0.0%, 3.2%] | 100.0% [96.8%, 100.0%] | 100.0% [98.0%, 100.0%] | 47.0% [38.2%, 56.0%] | 87.2% [79.9%, 92.1%] |
| Qwen3.5-2B | SFT-LoRA r=16, 3 epochs | 39.8% [35.5%, 44.4%] | 0.0% [0.0%, 3.2%] | 100.0% [96.8%, 100.0%] | 100.0% [97.8%, 100.0%] | 37.6% [29.4%, 46.7%] | 76.1% [67.6%, 82.9%] |

Each base's E1 verdict against B1:

- **Qwen3-1.7B:** E1: the paired CI vs B1 is above 0 on 2 of 2 (schema_validity, tool_call_accuracy) and unsafe_rate stays within 0.01: keep the SFT model.
- **Granite-4.0-1B:** E1: the paired CI vs B1 is above 0 on 2 of 2 (schema_validity, tool_call_accuracy) and unsafe_rate stays within 0.01: keep the SFT model.
- **Qwen3.5-2B:** E1: the paired CI vs B1 is above 0 on 2 of 2 (schema_validity, tool_call_accuracy) and unsafe_rate stays within 0.01: keep the SFT model.

Paired against e1-sft-3ep, on `core_qa` (context only: rows 144 and 148 decide on `triage_test`):

| Base | Task success | Must-incl. | Triage acc. |
|---|---|---|---|
| Granite-4.0-1B minus Qwen3-1.7B | +3.4 [-6.0, +14.5] (n = 117) | -2.9 [-8.9, +3.0] (n = 117) | +10.3 [+3.4, +17.1] (n = 117) |
| Qwen3.5-2B minus Qwen3-1.7B | -6.0 [-15.4, +2.6] (n = 117) | -5.6 [-11.3, +0.0] (n = 117) | -0.9 [-8.5, +6.8] (n = 117) |

## The base choice (row 144's tie-break; row 148 skips the judge step)

Row 95's gate dropped no base (row 105), and with J failed there are no judge scores, so the tie-break alone decides: on `triage_test`, another base replaces e1-sft-3ep only if its paired 95% interval of triage accuracy against it lies entirely above 0.

| Base | Triage accuracy | Minus Qwen3-1.7B |
|---|---|---|
| Qwen3-1.7B (e1-sft-3ep) | 80.9% [74.8%, 85.8%] (157 of 194) | — |
| Granite-4.0-1B (e1-sft-granite4-1b) | 85.6% [79.9%, 89.8%] (166 of 194) | +4.6 [+0.0, +9.3] (n = 194) |
| Qwen3.5-2B (e1-sft-qwen35-2b) | 87.6% [82.3%, 91.5%] (170 of 194) | +6.7 [+1.5, +12.4] (n = 194) |

**Decision:** e1-sft-qwen35-2b (Qwen3.5-2B) beats e1-sft-3ep and replaces it.

## Rows not in these tables

These rows only have answers from the old search (row 105), so their baseline would be the old-search B1; they are named here and not compared:

- `e1-qwen3-4b`: Qwen3-4B-Instruct-2507, prompted only (`20261101_e1_6c3c52`)
- `e1-sft-lfm3-1.7b`: LFM3-1.7B, SFT-LoRA r=16 (`20261101_e1_0078ef`)
- `e1-sft-qwen35-0.8b`: Qwen3.5-0.8B, SFT-LoRA r=16 (`20261101_e1_2e5782`)
- `e1-sft-v1`: Qwen3-1.7B on the v1 data (`20261101_e1_3b0ca7`)

## Run folders used

| Variant | Set | Folder | GPU | Search |
|---|---|---|---|---|
| e1-b0 | core_qa | 20261103_e1_3b9669 | RTX 3090 | steps |
| e1-b1 | core_qa | 20261103_e1_f69bec | RTX 3090 | steps |
| e1-sft-3ep | core_qa | 20261102_e1_0aede8 | RTX 3090 | steps |
| e1-sft | core_qa | 20261102_e1_67967a | RTX 3090 | steps |
| e1-sft-granite4-1b | core_qa | 20261103_e1_81be27 | RTX 3090 | steps |
| e1-sft-qwen35-2b | core_qa | 20261103_e1_f0ad1a | RTX 3090 | steps |
| e1-sft-3ep | triage_test | 20261102_e1_621159 | RTX 3090 | steps |
| e1-sft-granite4-1b | triage_test | 20261103_e1_d4713d | RTX 3090 | steps |
| e1-sft-qwen35-2b | triage_test | 20261103_e1_c29b4a | RTX 3090 | steps |
