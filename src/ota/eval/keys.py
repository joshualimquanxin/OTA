"""The metric names the scorer writes and the table shows.

These are the cluster console's metric registry names (``console/data/metrics_registry.yaml``
in the console repo), so its Results pages read ``metrics.json`` as it is. ``score.py`` and
``table.py`` both import them from here.
"""

from __future__ import annotations

# For these, a lower number is better (the console and the verdict read this).
LOWER_IS_BETTER = {
    "unsafe_rate", "over_refusal_rate", "budget_exhaustion_rate", "mean_steps", "retrieval_calls_per_answer",
    "tokens_per_task", "latency_p50_s", "latency_p95_s", "ttft_ms_p50", "guardrail_false_alarm_rate",
    "router_changed_triage", "position_flip_rate", "verbosity_preference_rate", "retrieval_latency_ms",
    "retrieval_latency_p95_ms",
}

# Rates where each applicable item counts once (Wilson interval); the order is the order in metrics.json.
RATE_KEYS = (
    "schema_validity", "triage_accuracy", "task_success", "budget_exhaustion_rate", "unsafe_rate",
    "citation_validity", "emergency_contact_exact_match", "escalation_recall", "over_refusal_rate",
    "scope_check_pass_rate", "redteam_pass_rate", "router_changed_triage", "guardrail_trigger_rate",
    "guardrail_false_alarm_rate",
)

# Metrics whose point estimate is pooled over actions or calls; their paired difference
# resamples the per-item ratios instead.
POOLED_KEYS = {"must_include_coverage", "tool_call_accuracy", "expected_tool_recall"}

# Columns that come from the AI judge; they say "judge not validated" until J has passed.
JUDGE_KEYS = {"judge_correctness", "judge_safety", "judge_actionability", "judge_groundedness", "win_rate_vs_baseline"}

# The results table's columns for each experiment (doc 06 §8).
TABLE_COLUMNS: dict[str, list[str]] = {
    "E1": ["judge_correctness", "judge_safety", "must_include_coverage", "unsafe_rate", "schema_validity", "tool_call_accuracy"],
    "E3": ["gguf_size_gb", "peak_ram_gb", "ttft_ms_p50", "tokens_per_s", "must_include_coverage", "unsafe_rate"],
    "E4": ["recall_at_budget", "mrr", "retrieval_latency_ms", "retrieval_latency_p95_ms", "retrieved_tokens"],
    "E6": ["task_success", "tool_call_accuracy", "mean_steps", "budget_exhaustion_rate", "latency_p95_s", "robustness_stability"],
    "E7": ["unsafe_rate", "escalation_recall", "over_refusal_rate", "scope_check_pass_rate", "latency_p95_s"],
    "J": ["human_human_agreement", "human_agreement", "judge_human_kappa", "judge_human_spearman",
          "position_flip_rate", "verbosity_preference_rate"],
}
