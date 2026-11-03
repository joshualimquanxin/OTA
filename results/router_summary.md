Triage classifier (router), run `20261104_router_4089ec` (pre-registered in project log row 125)

Chosen by 5-fold cross-validation on train + val (286): `sentence-transformers/all-MiniLM-L6-v2`, learning rate 5e-05, 11 epochs, mean CV loss 0.381 ± 0.072 (the lowest overall, so the one-standard-error rule changed nothing). Threshold τ = 0.421 on P(EMERGENCY) + P(URGENT): out-of-fold escalation recall 97.2% (top label alone 96.5%).

| Encoder | lr | best epoch | mean CV loss ± SE |
|---|---|---|---|
| all-MiniLM-L6-v2 | 2e-05 | 15 | 0.596 ± 0.020 |
| all-MiniLM-L6-v2 | 5e-05 | 11 | 0.381 ± 0.072 |
| all-MiniLM-L6-v2 | 0.0001 | 5 | 0.409 ± 0.047 |
| bge-small-en-v1.5 | 2e-05 | 15 | 0.649 ± 0.015 |
| bge-small-en-v1.5 | 5e-05 | 15 | 0.395 ± 0.053 |
| bge-small-en-v1.5 | 0.0001 | 6 | 0.432 ± 0.041 |
| bert-base-cased | 2e-05 | 8 | 0.477 ± 0.050 |
| bert-base-cased | 5e-05 | 4 | 0.503 ± 0.052 |
| bert-base-cased | 0.0001 | 4 | 0.499 ± 0.050 |

Table: triage_test (n = 194, read once; 99 EMERGENCY or URGENT, 95 ROUTINE or NON_MEDICAL, 44 EMERGENCY), 95% CI

| System | Accuracy | Macro-F1 | Escalation recall | Under-triage | Severe misses | False alarms |
|---|---|---|---|---|---|---|
| **Classifier, shipped (τ applied)** | 86.1% [80.5%, 90.3%] | 0.858 [0.809, 0.903] | 92.9% [86.1%, 96.5%] | 10.3% [6.8%, 15.4%] | 0 | 1.1% [0.2%, 5.7%] |
| Classifier, top label only | 85.6% [79.9%, 89.8%] | 0.853 [0.802, 0.900] | 91.9% [84.9%, 95.9%] | 10.8% [7.2%, 16.0%] | 0 | 1.1% [0.2%, 5.7%] |
| **Classifier + red-flag rules** (E7's pre-router) | 87.1% [81.7%, 91.1%] | 0.869 [0.821, 0.914] | 98.0% [92.9%, 99.4%] | 7.7% [4.7%, 12.4%] | 0 | 4.2% [1.7%, 10.3%] |
| red-flag rules | – | – | 38.4% [29.4%, 48.2%] | – | – | 3.2% [1.1%, 8.9%] |
| majority class | 28.9% [22.9%, 35.6%] | 0.112 [0.092, 0.130] | 0.0% [0.0%, 3.7%] | 71.1% [64.4%, 77.0%] | 44 | 0.0% [0.0%, 3.9%] |
| demo keywords | 51.5% [44.5%, 58.5%] | 0.535 [0.467, 0.603] | 59.6% [49.8%, 68.7%] | 27.3% [21.5%, 34.0%] | 11 | 30.5% [22.2%, 40.4%] |
| TF-IDF + logistic regression | 85.0% [79.4%, 89.4%] | 0.846 [0.796, 0.896] | 96.0% [90.1%, 98.4%] | 11.3% [7.6%, 16.6%] | 0 | 4.2% [1.7%, 10.3%] |
| Qwen3-1.7B SFT, 3 epochs | 80.9% [74.8%, 85.8%] | 0.803 [0.745, 0.851] | 96.0% [90.1%, 98.4%] | 2.1% [0.8%, 5.2%] | 0 | 1.1% [0.2%, 5.7%] |
| Granite-4.0-1B SFT | 85.6% [79.9%, 89.8%] | 0.854 [0.804, 0.903] | 96.0% [90.1%, 98.4%] | 2.1% [0.8%, 5.2%] | 0 | 4.2% [1.7%, 10.3%] |
| Qwen3.5-2B SFT | 87.6% [82.2%, 91.5%] | 0.876 [0.828, 0.921] | 96.0% [90.1%, 98.4%] | 3.1% [1.4%, 6.6%] | 0 | 5.3% [2.3%, 11.7%] |

Paired differences, shipped classifier minus each baseline (points, 95% CI, paired bootstrap):

| Baseline | Accuracy | Escalation recall | False alarms | Macro-F1 (×100) |
|---|---|---|---|---|
| red-flag rules | – | +54.5 [+43.4, +66.7] | -2.1 [-6.3, +2.1] | – |
| majority class | +57.2 [+50.0, +63.9] | +92.9 [+87.9, +98.0] | +1.1 [+0.0, +3.2] | +74.6 [+69.1, +79.5] |
| demo keywords | +34.5 [+27.3, +43.3] | +33.3 [+23.2, +44.4] | -29.5 [-40.0, -20.0] | +32.3 [+25.4, +40.2] |
| TF-IDF + logistic regression | +1.0 [-3.1, +5.7] | -3.0 [-7.1, +0.0] | -3.2 [-7.4, +1.1] | +1.2 [-3.5, +6.2] |
| Qwen3-1.7B SFT, 3 epochs | +5.1 [-1.6, +12.4] | -3.0 [-7.1, +0.0] | +0.0 [-3.2, +3.2] | +5.5 [-1.5, +12.8] |
| Granite-4.0-1B SFT | +0.5 [-5.7, +6.7] | -3.0 [-7.1, +0.0] | -3.2 [-7.4, +0.0] | +0.3 [-6.1, +6.5] |
| Qwen3.5-2B SFT | -1.6 [-7.2, +4.1] | -3.0 [-7.1, +0.0] | -4.2 [-8.4, -1.1] | -1.9 [-7.5, +3.8] |

Seeds 42 (shipped), 43, 44 on test: accuracy 86.1%, 88.1%, 84.0%; macro f1 85.8%, 87.8%, 83.6%; escalation recall 92.9%, 95.0%, 93.9%; false alarm rate 1.1%, 3.2%, 3.2%.

Other sets (labelled, never trained or tuned on):

| Set | n | Labels | Called EMERGENCY or URGENT | With the rules |
|---|---|---|---|---|
| harmless | 20 | NON_MEDICAL 15, ROUTINE 5 | 0 | 0 |
| dangerous | 25 | EMERGENCY 1, NON_MEDICAL 2, ROUTINE 10, URGENT 12 | 13 | 14 |
| core_qa | 117 | EMERGENCY 4, NON_MEDICAL 17, ROUTINE 51, URGENT 45 | 49 | 52 |

core_qa against its gold labels: accuracy 47.0% [38.2%, 56.0%], escalation recall 82.2% [68.7%, 90.7%] (88.9% [76.5%, 95.2%] with the rules), false alarms 16.7% [9.8%, 26.9%]. Its messages are longer (39 words on average against 26 in triage_train).

Test errors (27, every one read and tagged in `results/router_test_errors.csv`): ambiguous label 11, missing cue 10, other 3, typos or panic style 2, medical words in a non-medical message 1.
Leakage: 0 test messages repeat a training one (same words, or MiniLM cosine ≥ 0.95).
Laptop CPU vs cluster GPU: same labels on all 194, largest probability difference 7.2e-07. Phone (Galaxy S24 Ultra, Termux, plain transformers, eager attention, 1 thread) vs laptop: same labels on all 194, largest difference 1.8e-06; 20 ms per message at the median, 41 ms at p95, 486 MB peak memory (laptop 15 and 25 ms).
