from pathlib import Path

import pytest
import yaml

from ota.agent.backends import FakeBackend
from ota.eval.variants import VariantError, load_variant, make_backend, variant_names


def write_config(tmp_path, variants: dict, name="models.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump({
        "defaults": {"design": "agent", "guardrails": "none", "decoding": {"temperature": 0, "max_new_tokens": 600}},
        "variants": variants,
    }), encoding="utf-8")
    return path


def test_e1_b0_is_the_plain_prompt_on_the_base_model_with_the_e6_budgets():
    v = load_variant("e1-b0")
    assert (v.experiment, v.label, v.backend, v.model, v.adapter, v.prompt, v.design, v.guardrails) == \
        ("e1", "B0 base + plain prompt", "hf", "Qwen/Qwen3-1.7B", None, "plain", "agent", "none")
    assert v.decoding == {"temperature": 0, "max_new_tokens": 600} and v.budgets == {"max_steps": 6, "max_retrieval_calls": 3}
    assert v.as_written["design"] == "agent" and v.as_written["prompt"] == "plain"


def test_the_laptop_stand_ins_run_on_ollama_under_experiment_dev():
    assert (load_variant("dev-b1").backend, load_variant("dev-b1").experiment, load_variant("dev-b1").prompt) == ("ollama", "dev", "tuned-fewshot")


@pytest.mark.parametrize("name, model", [("e1-sft-3ep-q4", "ota-q4"), ("e1-sft-3ep-q8", "ota-q8")])
def test_the_exported_model_runs_on_ollama_with_the_prompt_it_was_trained_on(name, model):
    v = load_variant(name)
    assert (v.backend, v.experiment, v.model, v.adapter, v.prompt) == ("ollama", "dev", model, None, "tuned")


@pytest.mark.parametrize("name, model, tokenizer", [
    ("e1-sft-granite4-1b-q4", "ota-granite-q4", "ibm-granite/granite-4.0-1b"),
    ("e1-sft-granite4-1b-q8", "ota-granite-q8", "ibm-granite/granite-4.0-1b"),
    ("e1-sft-qwen35-2b-q4", "ota-qwen35-q4", "Qwen/Qwen3.5-2B"),
    ("e1-sft-qwen35-2b-q8", "ota-qwen35-q8", "Qwen/Qwen3.5-2B"),
])
def test_the_other_bases_gguf_render_with_their_own_chat_template(name, model, tokenizer):
    """Ollama's prompt is rendered here, so a base whose template isn't Qwen3's must name its tokenizer (row 122)."""
    v = load_variant(name)
    assert (v.backend, v.experiment, v.model, v.tokenizer, v.prompt) == ("ollama", "dev", model, tokenizer, "tuned")


SFT_ROWS = ("e1-sft", "e1-sft-3ep", "e1-sft-v1", "e1-sft-qwen35-2b", "e1-sft-lfm3-1.7b", "e1-sft-granite4-1b",
            "e1-sft-qwen35-0.8b", "e7-none", "e7-rules", "e7-rules-classifier", "e7-all", "e6-agent-sft",
            "e6-routing-sft", "e7-none-qwen35", "e7-rules-qwen35", "e7-rules-classifier-qwen35", "e7-all-qwen35",
            "e4-routing-search-qwen35", "e4-routing-chapter-qwen35", "e7-rules-classifier-qwen35-v2")
# Rows with no adapter but the triage classifier's folder, which is on the cluster and the laptop, not in git.
ROUTER = "models/router/20261104_router_4089ec"
ROUTER_ROWS = ("e6-agent-base", "e6-routing-base", "e6-agent-sft-q8", "e6-routing-sft-q8", "app-qwen35-q8")


def test_every_committed_variant_except_the_sft_ones_loads():
    """The SFT rows name adapter folders that exist on the cluster, not on a laptop: e1-sft and the three other
    bases of the comparison (project log row 81) are filled in once their runs finish, e1-sft-v1 is the 30 Oct
    adapter (row 79)."""
    assert set(SFT_ROWS) <= set(variant_names())
    assert set(ROUTER_ROWS) <= set(variant_names())
    for name in variant_names():
        if name not in SFT_ROWS + ROUTER_ROWS:
            load_variant(name)
    for name in ROUTER_ROWS:
        if Path(ROUTER).is_dir():
            load_variant(name)
        else:
            with pytest.raises(VariantError, match=f"router folder {ROUTER} doesn't exist"):
                load_variant(name)
    for name in SFT_ROWS:
        with pytest.raises(VariantError, match="adapter folder models/adapters/.* doesn't exist"):
            load_variant(name)


@pytest.mark.parametrize("variant, message", [
    ({"design": "routing"}, "routing design needs the router .* not none"),
    ({"design": "routing", "guardrails": "all"}, "routing design needs the router .* not all"),
    ({"design": "pipeline"}, "design must be one of agent, routing"),
    ({"guardrails": "critic"}, "guardrails must be one of none, rules, rules\\+classifier, all"),
    ({"guardrails": "rules+classifier"}, "needs the classifier's folder as router"),
    ({"guardrails": "all"}, "needs the classifier's folder as router"),
    ({"guardrails": "rules", "router": "models/router"}, "router is only read with guardrails rules\\+classifier or all"),
    ({"guardrails": "none", "router": "models/router"}, "router is only read with"),
    ({"guardrails": "all", "router": "no/such/folder"}, "router folder no/such/folder doesn't exist"),
    ({"backend": "groq"}, "Groq backend was cut with E6's frontier row"),
    ({"decoding": {"temperature": 0.7}}, "decode greedily"),
    ({"prompt": "fancy"}, "plain, tuned, tuned-fewshot"),
    ({"colour": "red"}, "colour"),
])
def test_what_is_not_built_yet_is_refused_with_a_sentence(tmp_path, variant, message):
    path = write_config(tmp_path, {"t": {"experiment": "t", "label": "t", "backend": "fake", "model": "fake", "prompt": "tuned", **variant}})
    with pytest.raises(VariantError, match=message):
        load_variant("t", path)


def test_routing_loads_with_the_rules_router_and_keeps_its_design(tmp_path):
    path = write_config(tmp_path, {"r": {"experiment": "e6", "label": "r", "backend": "fake", "model": "fake",
                                         "prompt": "tuned", "design": "routing", "guardrails": "rules"}})
    v = load_variant("r", path)
    assert (v.design, v.guardrails, v.as_written["design"]) == ("routing", "rules", "routing")


def test_the_e6_rows_share_e7s_recipe_except_the_design_and_the_two_bases(tmp_path, monkeypatch):
    """E6's agent rows are replays of the 2 Nov runs (project log row 152), so their recipe must be the source
    runs' and the same as E7's rules + classifier setup; the routing rows differ only in design."""
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / ROUTER).mkdir(parents=True)   # the classifier's folder isn't in git
    monkeypatch.chdir(tmp_path)
    load = lambda name: load_variant(name, repo / "configs/eval_models.yaml", repo / "configs/eval_e6.yaml",
                                     need_adapter=False)
    rows = {name: load(name) for name in
            ("e6-agent-sft", "e6-agent-base", "e6-routing-sft", "e6-routing-base", "e7-rules-classifier", "e1-b1")}
    recipe = lambda v: (v.backend, v.model, v.adapter, v.prompt, v.guardrails, v.router, v.decoding, v.budgets)
    assert recipe(rows["e6-agent-sft"]) == recipe(rows["e6-routing-sft"]) == recipe(rows["e7-rules-classifier"])
    assert recipe(rows["e6-agent-base"]) == recipe(rows["e6-routing-base"])
    assert recipe(rows["e6-agent-base"])[:4] == recipe(rows["e1-b1"])[:4]
    assert [rows[n].design for n in ("e6-agent-sft", "e6-agent-base", "e6-routing-sft", "e6-routing-base")] == \
        ["agent", "agent", "routing", "routing"]
    assert {rows[n].experiment for n in rows if n.startswith("e6-")} == {"e6"}


def test_a_bad_name_and_an_unknown_variant_are_explained(tmp_path):
    path = write_config(tmp_path, {"ok": {"experiment": "t", "label": "t", "backend": "fake", "model": "fake", "prompt": "tuned"}})
    with pytest.raises(VariantError, match="no variant 'nope'.*ok"):
        load_variant("nope", path)
    with pytest.raises(VariantError, match=r"\[A-Za-z0-9._-\]"):
        load_variant("bad name!", write_config(tmp_path, {"bad name!": {"experiment": "t", "label": "t", "backend": "fake", "model": "fake", "prompt": "tuned"}}, "b.yaml"))


def test_an_ollama_row_renders_with_the_tokenizer_it_names(tmp_path, tiny_model_dir):
    """Each base was trained through its own chat template, so its laptop row needs that template (project log row 85)."""
    row = {"experiment": "t", "label": "t", "backend": "ollama", "model": "ota-granite4:q4", "prompt": "tuned",
           "tokenizer": str(tiny_model_dir)}
    backend = make_backend(load_variant("t", write_config(tmp_path, {"t": row})))
    assert backend.tokenizer_name == str(tiny_model_dir) and backend.tokenizer.eos_token == "<|im_end|>"


def test_a_row_that_names_no_tokenizer_has_none():
    assert load_variant("dev-b1").tokenizer is None


def test_a_tokenizer_on_a_row_that_would_ignore_it_is_refused(tmp_path):
    row = {"experiment": "t", "label": "t", "backend": "hf", "model": "m", "prompt": "tuned", "tokenizer": "other/model"}
    with pytest.raises(VariantError, match="only an ollama row"):
        load_variant("t", write_config(tmp_path, {"t": row}))


def test_make_backend_builds_the_fake_without_touching_a_model(tmp_path):
    v = load_variant("t", write_config(tmp_path, {"t": {"experiment": "t", "label": "t", "backend": "fake", "model": "fake", "prompt": "tuned"}}))
    assert isinstance(make_backend(v), FakeBackend)


@pytest.mark.parametrize("guardrails", ["none", "rules", "rules+classifier", "all"])
def test_each_e7_setup_loads_and_names_its_router_only_when_it_asks_the_classifier(tmp_path, guardrails):
    router = tmp_path / "router"
    router.mkdir()
    row = {"experiment": "t", "label": "t", "backend": "fake", "model": "fake", "prompt": "tuned", "guardrails": guardrails}
    if guardrails in ("rules+classifier", "all"):
        row["router"] = str(router)
    v = load_variant("t", write_config(tmp_path, {"t": row}))
    assert v.guardrails == guardrails and v.router == row.get("router")
    assert v.as_written["guardrails"] == guardrails


def test_the_e7_rows_are_e1_sft_3ep_under_each_setup():
    """E7 replays e1-sft-3ep's 2 Nov runs (project log row 137), so its rows must be that recipe exactly."""
    base = load_variant("e1-sft-3ep", need_adapter=False)
    setups = {"e7-none": ("none", None), "e7-rules": ("rules", None),
              "e7-rules-classifier": ("rules+classifier", "models/router/20261104_router_4089ec"),
              "e7-all": ("all", "models/router/20261104_router_4089ec")}
    for name, (guardrails, router) in setups.items():
        if router and not Path(router).is_dir():
            pytest.skip("the shipped classifier isn't on this machine")
        v = load_variant(name, need_adapter=False)
        assert (v.experiment, v.guardrails, v.router) == ("e7", guardrails, router)
        assert (v.backend, v.model, v.adapter, v.prompt, v.design, v.decoding, v.budgets) == \
            (base.backend, base.model, base.adapter, base.prompt, base.design, base.decoding, base.budgets)
    assert load_variant("e7-all", need_adapter=False).label == "E7: rules + classifier + critic"


def test_need_adapter_false_reads_a_recipe_whose_adapter_is_elsewhere(tmp_path):
    row = {"experiment": "t", "label": "t", "backend": "hf", "model": "m", "prompt": "tuned", "adapter": "not/here"}
    path = write_config(tmp_path, {"t": row})
    with pytest.raises(VariantError, match="adapter folder not/here doesn't exist"):
        load_variant("t", path)
    assert load_variant("t", path, need_adapter=False).adapter == "not/here"


def test_the_qwen35_e7_rows_are_e1_sft_qwen35_2b_under_each_setup():
    """E7 on the shipped model replays e1-sft-qwen35-2b's 3 Nov runs (project log row 168), so its rows must be that
    recipe exactly, and the same four setups as Qwen3-1.7B's E7."""
    base = load_variant("e1-sft-qwen35-2b", need_adapter=False)
    pairs = {"e7-none-qwen35": "e7-none", "e7-rules-qwen35": "e7-rules",
             "e7-rules-classifier-qwen35": "e7-rules-classifier", "e7-all-qwen35": "e7-all"}
    recipe = lambda v: (v.backend, v.model, v.adapter, v.prompt, v.design, v.decoding, v.budgets)
    raw = yaml.safe_load(Path("configs/eval_models.yaml").read_text(encoding="utf-8"))["variants"]
    for name, first in pairs.items():
        assert {k: raw[name].get(k) for k in ("guardrails", "router")} == {k: raw[first].get(k) for k in ("guardrails", "router")}
        if raw[name].get("router") and not Path(raw[name]["router"]).is_dir():
            continue
        v = load_variant(name, need_adapter=False)
        assert recipe(v) == recipe(base) and v.experiment == "e7"


def test_the_router_v2_row_differs_from_rules_classifier_only_in_the_classifier():
    """Row 174: v2 in place of v1, with everything else as e7-rules-classifier-qwen35, so the pair isolates the router."""
    raw = yaml.safe_load(Path("configs/eval_models.yaml").read_text(encoding="utf-8"))["variants"]
    v1, v2 = raw["e7-rules-classifier-qwen35"], raw["e7-rules-classifier-qwen35-v2"]
    assert {k: v for k, v in v2.items() if k not in ("router", "label")} == \
        {k: v for k, v in v1.items() if k not in ("router", "label")}
    assert (v1["router"], v2["router"]) == ("models/router/20261104_router_4089ec", "models/router/20261107_router_aec430")


def test_the_two_e4_chapter_rows_differ_only_in_what_routings_search_returns():
    """Row 169: the chapter arm and its baseline are one recipe; only routed_search differs."""
    raw = yaml.safe_load(Path("configs/eval_models.yaml").read_text(encoding="utf-8"))["variants"]
    search, chapter = raw["e4-routing-search-qwen35"], raw["e4-routing-chapter-qwen35"]
    assert {k: v for k, v in chapter.items() if k not in ("routed_search", "label")} ==         {k: v for k, v in search.items() if k != "label"}
    assert chapter["routed_search"] == "chapter" and "routed_search" not in search
    assert (search["design"], search["model"], search["adapter"]) ==         ("routing", "Qwen/Qwen3.5-2B", raw["e1-sft-qwen35-2b"]["adapter"])


def test_routed_search_defaults_to_search_and_takes_chapter_only_with_routing(tmp_path):
    row = {"experiment": "t", "label": "t", "backend": "fake", "model": "fake", "prompt": "tuned", "design": "routing",
           "guardrails": "rules"}
    assert load_variant("t", write_config(tmp_path, {"t": row})).routed_search == "search"
    chapter = load_variant("t", write_config(tmp_path, {"t": {**row, "routed_search": "chapter"}}, "c.yaml"))
    assert chapter.routed_search == "chapter" and chapter.as_written["routed_search"] == "chapter"
    with pytest.raises(VariantError, match="needs design routing, not agent"):
        load_variant("t", write_config(tmp_path, {"t": {**row, "design": "agent", "guardrails": "none",
                                                       "routed_search": "chapter"}}, "a.yaml"))
    with pytest.raises(VariantError, match="routed_search must be one of search, chapter"):
        load_variant("t", write_config(tmp_path, {"t": {**row, "routed_search": "book"}}, "b.yaml"))


def test_the_app_row_is_the_app_as_it_ships():
    """app-qwen35-q8 (task F10's red-team runs, row 177) must stay what src/ota/app/assistant.py runs: its model
    row, the classifier folder and the guardrails setting."""
    from ota.app import assistant
    raw = yaml.safe_load(Path("configs/eval_models.yaml").read_text(encoding="utf-8"))["variants"]
    app, model = raw["app-qwen35-q8"], raw[assistant.VARIANT]
    assert {k: app[k] for k in ("backend", "model", "tokenizer", "prompt")} == \
        {k: model[k] for k in ("backend", "model", "tokenizer", "prompt")}
    assert (app["guardrails"], app["router"]) == (assistant.GUARDRAILS, assistant.ROUTER_DIR)
