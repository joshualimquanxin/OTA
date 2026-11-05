"""E6's report on small run folders: the slots and refusals, the four paired differences, every decision case,
the two trajectory rules, the robustness column and the same bytes on a second run."""
import json

import pytest
import yaml

from ota.eval import e6_report

BUDGET = 90.0
ENV = "gpu_name: NVIDIA GeForce RTX 3090\nmachine: aloha\n"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def output(item_id, success, *, steps=2, budget_exhausted=False, latency_s=10.0):
    return {"item_id": item_id, "triage": "URGENT", "task_success": success,
            "failure_cause": None if success else "reasoning error", "steps": steps,
            "budget_exhausted": budget_exhausted, "latency_s": latency_s}


def rate(k, n):
    return {"value": k / n, "ci95": [max(0.0, k / n - 0.1), min(1.0, k / n + 0.1)], "n": n, "ci_method": "wilson"}


def folder(tmp_path, name, design="agent", model="sft", successes=(True, False), *, rows=None, eval_set="core_qa",
           backend="hf", experiment="e6", traces=(), metrics=None, scored=True, eval_set_path=None, env=ENV,
           replayed_from=None):
    run = tmp_path / name
    run.mkdir()
    config = {"experiment": experiment, "design": design, "backend": backend, "eval_set": eval_set,
              "adapter": "models/adapters/20261101_e1-sft_ea67f0" if model == "sft" else None,
              "model": "ota-q8" if backend == "ollama" else "Qwen/Qwen3-1.7B", "eval_set_path": eval_set_path}
    if replayed_from:
        config["replayed_from"] = replayed_from
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    rows = rows if rows is not None else [output(f"core-{i:04d}", s) for i, s in enumerate(successes, 1)]
    write_jsonl(run / "outputs.jsonl", rows)
    write_jsonl(run / "traces.jsonl", list(traces))
    (run / "env.txt").write_text(env, encoding="utf-8")
    if scored:
        k = sum(1 for row in rows if row.get("task_success") is True)
        metrics = metrics if metrics is not None else {
            "task_success": rate(k, len(rows)), "tool_call_accuracy": rate(9, 10), "budget_exhaustion_rate": rate(0, len(rows)),
            "mean_steps": {"value": 2.25, "ci95": [2.0, 2.5], "n": len(rows), "ci_method": "bootstrap"},
            "latency_p95_s": {"value": 8.1, "ci95": [7.8, 8.5], "n": len(rows), "ci_method": "bootstrap"}}
        (run / "metrics.json").write_text(json.dumps({"experiment": "E6", "metrics": metrics}), encoding="utf-8")
    return run


def timing_run(tmp_path, name, design, latencies):
    rows = [output(f"core-{i:04d}", None, latency_s=t) for i, t in enumerate(latencies, 1)]
    return folder(tmp_path, name, design, None, rows=rows, backend="ollama", scored=False,
                  env="machine: LAPTOP-JOSHUA\n")


@pytest.fixture
def four(tmp_path):
    """The four core_qa runs: task success per item hand-picked so each difference is a round number."""
    return [folder(tmp_path, "20261106_e6_aaaaaa", "agent", "sft", (True, True, True, False)),
            folder(tmp_path, "20261106_e6_bbbbbb", "routing", "sft", (True, True, False, False)),
            folder(tmp_path, "20261106_e6_cccccc", "agent", "base", (True, False, False, False)),
            folder(tmp_path, "20261106_e6_dddddd", "routing", "base", (False, False, False, False))]


# ------------------------------------------------------------------------------------- slots and refusals
def test_each_folder_gets_its_slot_from_the_config(tmp_path, four):
    robust = folder(tmp_path, "r", "routing", "sft", eval_set="robustness")
    laptop = timing_run(tmp_path, "t", "agent", [30.0, 40.0])
    folders = e6_report.read_folders([*four, robust, laptop])
    assert set(folders) == {("core_qa", "agent", "sft"), ("core_qa", "routing", "sft"), ("core_qa", "agent", "base"),
                            ("core_qa", "routing", "base"), ("robustness", "routing", "sft"),
                            ("timing", "agent", None)}
    assert folders[("timing", "agent", None)].metrics == {}     # a timing run need not be scored
    assert e6_report.slot_name("core_qa", "agent", "base") == "agent / base on core_qa"


def test_a_missing_slot_is_shown_as_not_run(four):
    text = e6_report.render(e6_report.read_folders(four[:3]), BUDGET)
    assert "| routing / base | not run |" in text
    assert "not run (routing / base on core_qa)" in text


@pytest.mark.parametrize("make, message", [
    (lambda p: folder(p, "x", experiment="e1"), "is from experiment e1, not e6"),
    (lambda p: folder(p, "x", design="react"), "has design react in config.yaml"),
    (lambda p: folder(p, "x", design=None), "has design (none given)"),
    (lambda p: folder(p, "x", scored=False), "has no metrics.json; score it first"),
    (lambda p: folder(p, "x", rows=[output("core-0001", True), output("core-0002", None)]),
     "1 of the 2 answers in"),
    (lambda p: folder(p, "x", eval_set="harmless"), "answered harmless"),
    (lambda p: folder(p, "x", backend="groq"), "frontier run on groq"),
])
def test_a_folder_e6_cannot_use_is_refused_in_one_sentence(tmp_path, capsys, make, message):
    assert e6_report.main([str(make(tmp_path)), "--out", str(tmp_path / "e6.md")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error: ") and message in err and err.count("\n") == 1
    assert not (tmp_path / "e6.md").exists()


def test_two_folders_for_one_slot_are_refused(tmp_path, capsys):
    a, b = folder(tmp_path, "a"), folder(tmp_path, "b")
    assert e6_report.main([str(a), str(b), "--out", str(tmp_path / "e6.md")]) == 2
    assert "two run folders for agent / SFT on core_qa" in capsys.readouterr().err


def test_an_eval_config_without_the_latency_budget_is_refused(tmp_path, capsys):
    config = tmp_path / "eval_e6.yaml"
    config.write_text("experiment: E6\n", encoding="utf-8")
    assert e6_report.main([str(folder(tmp_path, "a")), "--eval-config", str(config)]) == 2
    assert "budgets.latency_p95_s" in capsys.readouterr().err


# ------------------------------------------------------------------------------------- harness vs model
def test_the_four_paired_differences(four):
    rows = e6_report.effects(e6_report.read_folders(four))
    got = {(r["kind"], r["within"]): r["paired"] for r in rows}
    # agent/SFT 3 of 4, routing/SFT 2 of 4, agent/base 1 of 4, routing/base 0 of 4
    assert got[("design", "SFT")]["diff"] == pytest.approx(-0.25)
    assert got[("design", "base")]["diff"] == pytest.approx(-0.25)
    assert got[("model", "agent")]["diff"] == pytest.approx(0.5)
    assert got[("model", "routing")]["diff"] == pytest.approx(0.5)
    for entry in got.values():
        assert entry["n"] == 4 and entry["ci95"][0] <= entry["diff"] <= entry["ci95"][1]
    sentence = e6_report.compare_effects(rows)
    assert sentence == ("In size, the design effects (-25.0 and -25.0 points) are smaller than the model effects "
                        "(+50.0 and +50.0 points).")


def test_a_difference_pairs_only_the_items_both_runs_answered(tmp_path):
    a = folder(tmp_path, "a", "agent", "sft", (True, True, True))
    b = folder(tmp_path, "b", "routing", "sft", (False, False))
    folders = e6_report.read_folders([a, b])
    entry = e6_report.paired(folders[("core_qa", "agent", "sft")], folders[("core_qa", "routing", "sft")])
    assert entry["n"] == 2 and entry["diff"] == pytest.approx(1.0)


def test_the_effects_table_in_the_markdown(four):
    text = e6_report.render(e6_report.read_folders(four), BUDGET)
    assert "| Design | SFT | routing - agent | -25.0 [" in text
    assert "| Model | routing | SFT - base | +50.0 [" in text and "(n = 4) |" in text


# ------------------------------------------------------------------------------------- the decision
def decision(tmp_path, agent, routing, agent_times=None, routing_times=None):
    paths = [folder(tmp_path, "agent", "agent", "sft", agent), folder(tmp_path, "routing", "routing", "sft", routing)]
    if agent_times:
        paths.append(timing_run(tmp_path, "agent-laptop", "agent", agent_times))
    if routing_times:
        paths.append(timing_run(tmp_path, "routing-laptop", "routing", routing_times))
    return e6_report.decide(e6_report.read_folders(paths), BUDGET)


def test_the_agent_is_chosen_when_better_and_fast_enough(tmp_path):
    result = decision(tmp_path, [True] * 10, [False] * 10, agent_times=[40.0] * 19 + [80.0])
    assert result["case"] == e6_report.AGENT and result["quality"]["ci95"][0] > 0
    assert "Choose the agent design" in result["decision"] and result["notes"] == []


def test_routing_is_kept_when_better(tmp_path):
    result = decision(tmp_path, [False] * 10, [True] * 10)   # no timing needed: the agent can't be chosen
    assert result["case"] == e6_report.ROUTING_BETTER and "routing is better" in result["decision"]


def test_routing_is_kept_when_no_difference_is_shown(tmp_path):
    result = decision(tmp_path, [True, False] * 5, [True, False] * 5)
    assert result["case"] == e6_report.NO_DIFFERENCE
    assert "no difference shown" in result["decision"] and "fewer model calls" in result["decision"]


def test_routing_is_kept_when_the_agent_is_better_but_over_the_latency_line(tmp_path):
    result = decision(tmp_path, [True] * 10, [False] * 10, agent_times=[100.0] * 20, routing_times=[95.0] * 20)
    assert result["case"] == e6_report.OVER_LATENCY
    assert "over the 90 s line" in result["decision"] and "100.0 s" in result["decision"]
    assert result["notes"] == ["The routing design's laptop p95, 95.0 s, is over the 90 s line."]


def test_a_design_over_the_line_is_named_whatever_the_decision(tmp_path):
    result = decision(tmp_path, [False] * 10, [True] * 10, agent_times=[120.0] * 5)
    assert result["case"] == e6_report.ROUTING_BETTER
    assert result["notes"] == ["The agent design's laptop p95, 120.0 s, is over the 90 s line."]


def test_the_decision_waits_for_a_missing_folder(tmp_path):
    only_agent = e6_report.read_folders([folder(tmp_path, "agent", "agent", "sft", [True] * 4)])
    result = e6_report.decide(only_agent, BUDGET)
    assert result["case"] == e6_report.UNDECIDED and "no run folder for routing / SFT on core_qa" in result["decision"]
    (tmp_path / "b").mkdir()
    no_timing = decision(tmp_path / "b", [True] * 10, [False] * 10)   # the agent wins, so its timing is needed
    assert no_timing["case"] == e6_report.UNDECIDED and "laptop timing, agent is not run" in no_timing["decision"]


def test_the_decision_section_in_the_markdown(tmp_path):
    paths = [folder(tmp_path, "agent", "agent", "sft", [True] * 10), folder(tmp_path, "routing", "routing", "sft", [False] * 10),
             timing_run(tmp_path, "laptop", "agent", [50.0, 60.0])]
    text = e6_report.render(e6_report.read_folders(paths), BUDGET)
    assert "## Decision (pre-registered, project log row 153)" in text
    assert "- Laptop p95, agent: 59.5 s" in text and "- Laptop p95, routing: not run" in text
    assert "**Decision:** Choose the agent design" in text
    assert "| agent | ota-q8 | 2 | 55.0 | 59.5 | yes | LAPTOP-JOSHUA |" in text


# ------------------------------------------------------------------------------------- trajectories
def tool(item_id, step, name, args, ok=True, result="done", agent="assistant"):
    return {"run_id": "r", "item_id": item_id, "step": step, "agent": agent, "tool": name, "args": args, "ok": ok,
            "error": None if ok else "unknown tool", "latency_ms": 3, "result": result}


def answer_line(item_id, step):
    return tool(item_id, step, None, None, result='{"triage": "URGENT", "steps": ["Call 119 now."]}')


@pytest.fixture
def agent_runs(tmp_path):
    eval_set = tmp_path / "core_qa.jsonl"
    write_jsonl(eval_set, [{"id": "core-0003", "user_message": "My friend cut his shin on a rock.\nIt won't stop.",
                            "gold_triage": "URGENT"}])
    sft_rows = [output("core-0001", True, steps=1),          # one turn: too short
                output("core-0002", True, steps=2),          # a failed tool call
                output("core-0003", True, steps=3),          # the clean one
                output("core-0004", True, steps=2)]          # also clean, but a higher id
    sft_traces = [answer_line("core-0001", 1),
                  tool("core-0002", 1, "wind_chill", {"t": 1}, ok=False), answer_line("core-0002", 2),
                  tool("core-0003", 1, "emergency_contacts", {"country_code": "JP"},
                       result="110 (police), 119 (fire and ambulance)"),
                  tool("core-0003", 2, "search_manuals", {"query": "shin wound", "country": "JP"},
                       result="1 piece: ifrc2025_s265_c01"),
                  answer_line("core-0003", 3),
                  tool("core-0004", 1, "search_manuals", {"query": "x"}), answer_line("core-0004", 2)]
    sft = folder(tmp_path, "sft", "agent", "sft", rows=sft_rows, traces=sft_traces, eval_set_path=str(eval_set))
    base_rows = [output("core-0001", False), output("core-0002", False, budget_exhausted=True, steps=6),
                 output("core-0003", True)]
    base = folder(tmp_path, "base", "agent", "base", rows=base_rows,
                  traces=[tool("core-0002", s, "search_manuals", {"query": f"try {s}"}) for s in range(1, 4)],
                  eval_set_path=str(tmp_path / "missing.jsonl"))
    write_jsonl(base / "conversations.jsonl", [
        {"item_id": "core-0002", "messages": [{"role": "system", "content": "You are OTA."},
                                              {"role": "user", "content": "Trip details: Japan (JP).\n\nI am lost."}]}])
    return sft, base


def test_the_clean_trajectory_rule(agent_runs):
    folders = e6_report.read_folders(agent_runs)
    assert e6_report.pick_clean(folders[("core_qa", "agent", "sft")]) == "core-0003"


def test_the_went_wrong_rule_and_its_fallback(tmp_path, agent_runs):
    folders = e6_report.read_folders(agent_runs)
    assert e6_report.pick_wrong(folders[("core_qa", "agent", "base")]) == ("core-0002", e6_report.WRONG_RULE)
    none_ran_out = e6_report.read_folders([folder(tmp_path, "b2", "agent", "base", (True, False, False))])
    assert e6_report.pick_wrong(none_ran_out[("core_qa", "agent", "base")]) == ("core-0002", e6_report.WRONG_FALLBACK)


def test_the_trajectories_in_the_markdown(agent_runs):
    text = e6_report.render(e6_report.read_folders(agent_runs), BUDGET)
    clean = text[text.index("### Clean: core-0003 (agent / SFT on core_qa)"):text.index("### Went wrong")]
    assert f"Picked by the rule: {e6_report.CLEAN_RULE}." in clean
    assert "User message (from the eval set):\n\n> My friend cut his shin on a rock.\n> It won't stop." in clean
    assert "- Gold triage: URGENT\n- System triage: URGENT\n- Task success: true\n- Failure cause: —" in clean
    assert ('1. step 1 · assistant · emergency_contacts · `{"country_code":"JP"}` · ok · '
            '`110 (police), 119 (fire and ambulance)`') in clean
    assert "3. step 3 · assistant · no tool · — · ok · `{\"triage\": \"URGENT\"" in clean
    assert clean.rstrip().endswith("Annotation: written by hand in results/e6_trajectories.md (running this report again leaves it alone).")
    wrong = text[text.index("### Went wrong: core-0002 (agent / base on core_qa)"):text.index("## Run folders used")]
    assert f"Picked by the rule: {e6_report.WRONG_RULE}." in wrong
    assert "User message (from the conversations.jsonl):\n\n> Trip details: Japan (JP).\n>\n> I am lost." in wrong
    assert "- Gold triage: —" in wrong and "- Failure cause: reasoning error" in wrong


def test_a_trace_line_cuts_long_args_and_names_errors():
    line = e6_report.trace_line({"step": 2, "agent": "router", "tool": "search_manuals", "args": {"query": "x" * 300},
                                 "ok": False, "error": "no such\npiece", "result": None})
    args = line.split(" · ")[3]
    assert len(args) == e6_report.ARGS_CHARS + 2 and args.endswith("...`")
    assert line.startswith("step 2 · router · search_manuals") and line.endswith("error: no such piece · —")


# ------------------------------------------------------------------------------------- robustness and the bytes
def table_e6(text):
    return text[text.index("## Table E6"):text.index("### Robustness detail")]


def test_robustness_shows_not_run_without_its_folder_and_the_keys_it_has_with_one(tmp_path, four):
    text = e6_report.render(e6_report.read_folders(four), BUDGET)
    assert table_e6(text).count("| not run |") == 4 and "No robustness run was given." in text
    robust = folder(tmp_path, "robust", "agent", "sft", eval_set="robustness",
                    metrics={"task_success": rate(1, 2), "robustness_stability": rate(72, 90)})
    path = robust / "metrics.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")),
                                "robustness": {"by_perturbation": {"typos": rate(27, 30), "units": 0.8},
                                               "n_clean": 30, "excluded": ["core-0007"]}}), encoding="utf-8")
    text = e6_report.render(e6_report.read_folders([*four, robust]), BUDGET)
    assert "| agent / SFT | 75.0% [65.0%, 85.0%] (n = 4) |" in text and "| 80.0% [70.0%, 90.0%] (n = 90) |" in text
    assert "| agent / SFT | 80.0% [70.0%, 90.0%] (n = 90) | 90.0% [80.0%, 100.0%] (n = 30) | 80.0% | — | — | — | 30 | 1 | — |" in text
    assert table_e6(text).count("| not run |") == 3


def test_a_replayed_row_counts_as_its_source_runs_gpu(tmp_path):
    replay_env = ("gpu_name: cpu\nmachine: JoshuaLim\nsource_gpu_name: NVIDIA GeForce RTX 3090\n"
                  "source_machine: aloha\n")
    agent = folder(tmp_path, "20261106_e6_eeeeee", "agent", "sft", env=replay_env,
                   replayed_from="results/runs/20261102_e1_0aede8")
    routing = folder(tmp_path, "20261106_e6_ffffff", "routing", "sft")
    text = e6_report.render(e6_report.read_folders([agent, routing]), BUDGET)
    assert "| p95 latency, s (RTX 3090) |" in text and "different GPUs" not in text
    assert "agent / SFT is a replay of earlier runs (project log row 152)" in text
    assert ("| agent / SFT on core_qa | 20261106_e6_eeeeee | NVIDIA GeForce RTX 3090 "
            "| JoshuaLim, replaying 20261102_e1_0aede8 |") in text


def test_runs_on_different_gpus_are_named(tmp_path):
    agent = folder(tmp_path, "a", "agent", "sft", env="gpu_name: NVIDIA L40S\n")
    routing = folder(tmp_path, "r", "routing", "sft")
    text = e6_report.render(e6_report.read_folders([agent, routing]), BUDGET)
    assert "| p95 latency, s |" in text
    assert "ran on different GPUs (NVIDIA GeForce RTX 3090, NVIDIA L40S)" in text


def test_the_same_folders_give_the_same_bytes(tmp_path, four, capsys):
    paths = [*map(str, four), str(timing_run(tmp_path, "laptop", "routing", [12.0, 30.0, 18.0]))]
    first, second = tmp_path / "one.md", tmp_path / "two.md"
    assert e6_report.main([*paths, "--out", str(first)]) == 0
    assert e6_report.main(list(reversed(paths)) + ["--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    text = first.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert "| agent / SFT on core_qa | 20261106_e6_aaaaaa | NVIDIA GeForce RTX 3090 | aloha |" in text
    assert "| p95 latency, s (RTX 3090) |" in text
    text.encode("cp1252")   # a Windows console that isn't UTF-8 can print it
