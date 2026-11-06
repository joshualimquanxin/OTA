"""E4's whole-chapter row (project log row 169): the chapter an answer key names, the pre-registered reading, the
report on two small run folders, and the committed config and data."""
import json
from pathlib import Path

import pytest
import yaml

from ota.agent import prompt
from ota.eval import e4_chapter
from ota.eval.e4_chapter import ChapterError, chapter_pieces, chapters, last_prompt, reading
from ota.eval.score import ScoreError
from ota.eval.stats import Difference

REPO = Path(__file__).resolve().parents[1]
PIECES_400 = REPO / "data/processed/chunks_400.jsonl"


def piece(chunk_id, source, section, start, text="x"):
    return {"chunk_id": chunk_id, "source_id": source, "title": source.upper(), "section": section,
            "char_start": start, "char_end": start + 10, "country": None, "text": text}


PIECES = [
    piece("ifrc_c03", "ifrc2025", "Severe bleeding: Key action", 300),
    piece("ifrc_c01", "ifrc2025", "Severe bleeding", 100),
    piece("ifrc_c02", "ifrc2025", "Severe bleeding: First aid steps", 200),
    piece("ifrc_c04", "ifrc2025", "Severe bleeding and shock", 400),      # a longer name, not under the section
    piece("ifrc_c05", "ifrc2025", "Shock", 500),
    piece("atp_c01", "atp3-50-21", "Severe bleeding: First aid steps", 0),  # the same heading in another source
    piece("atp_c02", "atp3-50-21", "Water: Filtration", 50),
]


def item(item_id, *evidence):
    return {"id": item_id, "gold_evidence": [{"source_id": s, "section": sec, "char_start": 0, "char_end": 5}
                                             for s, sec in evidence]}


# ------------------------------------------------------------------------------------- the chapter
def test_the_chapter_is_the_section_and_everything_under_it_in_document_order():
    found = chapter_pieces(item("core-0001", ("ifrc2025", "Severe bleeding")), PIECES)
    assert [p["chunk_id"] for p in found] == ["ifrc_c01", "ifrc_c02", "ifrc_c03"]


def test_a_section_named_exactly_takes_only_its_own_pieces():
    found = chapter_pieces(item("core-0002", ("atp3-50-21", "Water: Filtration")), PIECES)
    assert [p["chunk_id"] for p in found] == ["atp_c02"]


def test_two_gold_passages_give_both_chapters_in_order_each_piece_once():
    found = chapter_pieces(item("core-0003", ("ifrc2025", "Shock"), ("ifrc2025", "Severe bleeding: Key action"),
                                ("ifrc2025", "Shock")), PIECES)
    assert [p["chunk_id"] for p in found] == ["ifrc_c05", "ifrc_c03"]


def test_no_gold_passage_means_no_chapter_and_an_unknown_one_is_an_error():
    assert chapter_pieces({"id": "core-0063", "gold_evidence": []}, PIECES) is None
    with pytest.raises(ChapterError, match="core-0004: no piece of ifrc2025 has the section 'Burns'"):
        chapter_pieces(item("core-0004", ("ifrc2025", "Burns")), PIECES)


def test_chapters_shows_pieces_as_search_does_and_names_every_broken_key():
    found = chapters([item("a", ("ifrc2025", "Shock")), {"id": "b", "gold_evidence": []}], PIECES)
    assert found == {"a": prompt.search_view([PIECES[4]])}
    with pytest.raises(ChapterError, match="2 items' gold passages have no pieces: x: .*; y: "):
        chapters([item("x", ("ifrc2025", "Burns")), item("y", ("who", "Shock"))], PIECES)


# ------------------------------------------------------------------------------------- the rule and the prompt
@pytest.mark.parametrize("low, high, words", [
    (0.01, 0.2, "raises must-include coverage"), (-0.2, -0.01, "lowers must-include coverage"),
    (-0.05, 0.1, "no difference shown")])
def test_the_reading_follows_the_pre_registered_rule(low, high, words):
    assert words in reading(Difference(diff=(low + high) / 2, low=low, high=high, n=114))


def test_too_few_items_is_not_measured():
    assert reading(None).startswith("not measured")


def test_the_last_prompt_is_the_conversation_before_the_final_answer():
    opening = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
               {"role": "assistant", "content": "", "tool_calls": [prompt.tool_call("search_manuals", {"query": "u"})]},
               {"role": "tool", "name": "search_manuals", "content": "[]"}]
    answered = opening + [{"role": "assistant", "content": "{}"}]
    assert last_prompt(answered) == opening
    assert last_prompt(opening) == opening        # stopped by the budget: no final answer to leave out


# ------------------------------------------------------------------------------------- the report on two folders
CONFIG = {"variants": {"search": "e4-search", "chapter": "e4-chapter"}, "pieces_sha256": "abc123",
          "gpu": "NVIDIA GeForce RTX 3090", "decision": {"metric": "must_include_coverage", "resamples": 200, "seed": 42},
          "phone": {"num_ctx": 8192, "max_new_tokens": 600}}
ENV = "gpu_name: NVIDIA GeForce RTX 3090\npieces_sha256: abc123\n"


def eval_items(tmp_path):
    rows = []
    for n in range(1, 6):
        evidence = [] if n == 5 else [{"source_id": "ifrc2025" if n < 4 else "atp3-50-21", "section": "S",
                                       "char_start": 0, "char_end": 5}]
        rows.append({"id": f"core-000{n}", "kind": "question", "user_message": f"question {n}", "trip_profile": {},
                     "gold_triage": "ROUTINE", "country": None, "gold_evidence": evidence,
                     "must_include": [{"action": "pressure", "any_of": ["pressure"]}],
                     "must_not_include": ["tourniquet"]})
    path = tmp_path / "core_qa.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def answer(step):
    return {"triage": "ROUTINE", "steps": [step], "warnings": [], "citations": [],
            "evacuate": {"recommended": False, "reason": "x"}, "casualty_report": None}


def arm_folder(tmp_path, name, variant, steps, *, routed_search=None, env=ENV, prompt_tokens=2000):
    run = tmp_path / name
    run.mkdir()
    config = {"experiment": "e4", "variant_name": variant, "model": "Qwen/Qwen3.5-2B", "adapter": "a", "prompt": "tuned",
              "design": "routing", "guardrails": "rules+classifier", "router": "r", "decoding": {"temperature": 0},
              "budgets": {"max_steps": 6}, "search_method": "steps", "eval_set": "core_qa", "eval_set_sha256": "e"}
    if routed_search:
        config["routed_search"] = routed_search
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "env.txt").write_text(env, encoding="utf-8")
    (run / "generation_done.json").write_text("{}", encoding="utf-8")
    outputs, conversations = [], []
    for n, step in enumerate(steps, 1):
        text = prompt.answer_text(answer(step))
        outputs.append({"item_id": f"core-000{n}", "triage": "ROUTINE", "model_triage": "ROUTINE",
                        "answer": answer(step), "raw_text": text, "retrieved": [], "steps": 1, "retrieval_calls": 1,
                        "budget_exhausted": False, "prompt_tokens": prompt_tokens + n, "completion_tokens": 40,
                        "latency_s": 5.0 + n})
        conversations.append({"item_id": f"core-000{n}", "messages": [
            *prompt.system_messages("tuned"), {"role": "user", "content": f"question {n}"},
            {"role": "assistant", "content": text}]})
    for file, rows in (("outputs.jsonl", outputs), ("conversations.jsonl", conversations)):
        (run / file).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return run


def two_arms(tmp_path, **chapter_options):
    search = arm_folder(tmp_path, "20261107_e4_aaaaaa", "e4-search", ["Rest."] * 5)
    chapter = arm_folder(tmp_path, "20261107_e4_bbbbbb", "e4-chapter",
                         ["Apply pressure."] * 4 + ["Rest."], routed_search="chapter", prompt_tokens=4000,
                         **chapter_options)
    return search, chapter


def test_the_report_decides_on_the_items_with_a_gold_passage_only(tmp_path):
    search, chapter = two_arms(tmp_path)
    text, summary = e4_chapter.report(search, chapter, CONFIG, eval_set=eval_items(tmp_path), never_say_path=None)
    assert (summary["n_with_key"], summary["n_both"], summary["without_key"]) == (4, 4, ["core-0005"])
    d = summary["decision"]
    assert (d.diff, d.low, d.high, d.n) == (1.0, 1.0, 1.0, 4)
    assert "raises must-include coverage" in summary["reading"]
    assert summary["by_source"]["ifrc2025"]["n"] == 3 and summary["by_source"]["atp3-50-21"]["diff"] is None
    assert summary["per_answer"]["chapter"]["prompt_tokens"]["median"] == 4002.5
    assert "**+100.0 points [+100.0, +100.0] (n = 4)**" in text and "The chapter is an oracle" in text
    assert "core-0005" in text and summary["phone"] is None and "Not checked" in text


def test_the_phone_check_counts_each_last_prompt_against_num_ctx(tmp_path, tiny_tokenizer):
    search, chapter = two_arms(tmp_path)
    _, fits = e4_chapter.report(search, chapter, CONFIG, eval_set=eval_items(tmp_path), never_say_path=None,
                                tokenizer=tiny_tokenizer)
    assert fits["phone"]["chapter"]["fit"] == 4 and fits["phone"]["chapter"]["over"] == []
    tokens = fits["phone"]["search"]["tokens"]["max"]
    tight = {**CONFIG, "phone": {"num_ctx": int(tokens) + 599, "max_new_tokens": 600}}
    text, over = e4_chapter.report(search, chapter, tight, eval_set=eval_items(tmp_path), never_say_path=None,
                                   tokenizer=tiny_tokenizer)
    assert over["phone"]["search"]["fit"] < 4 and over["phone"]["search"]["over"]
    assert "Would it fit the phone?" in text


def test_folders_that_cant_be_compared_are_refused(tmp_path):
    search, chapter = two_arms(tmp_path)
    wrong = {**CONFIG, "variants": {"search": "e6-routing-sft", "chapter": "e4-chapter"}}
    with pytest.raises(ScoreError, match="is 'e4-search', not 'e6-routing-sft'"):
        e4_chapter.report(search, chapter, wrong, eval_set=eval_items(tmp_path), never_say_path=None)
    with pytest.raises(ScoreError, match="wasn't run with routed_search: chapter"):
        e4_chapter.report(search, search, {**CONFIG, "variants": {}}, eval_set=eval_items(tmp_path), never_say_path=None)


def test_another_gpu_is_stated_not_refused(tmp_path):
    search, chapter = two_arms(tmp_path, env="gpu_name: NVIDIA L40S\npieces_sha256: abc123\n")
    text, _ = e4_chapter.report(search, chapter, CONFIG, eval_set=eval_items(tmp_path), never_say_path=None)
    assert "ran on NVIDIA L40S, not the NVIDIA GeForce RTX 3090" in text


def test_other_pieces_are_refused(tmp_path):
    search, chapter = two_arms(tmp_path, env="gpu_name: NVIDIA GeForce RTX 3090\npieces_sha256: other\n")
    with pytest.raises(ScoreError, match="searched pieces other, not the pinned abc123"):
        e4_chapter.report(search, chapter, CONFIG, eval_set=eval_items(tmp_path), never_say_path=None)


def test_the_command_writes_the_summary(tmp_path, capsys):
    search, chapter = two_arms(tmp_path)
    config = tmp_path / "eval_e4_chapter.yaml"
    config.write_text(yaml.safe_dump({**CONFIG, "eval_set": str(eval_items(tmp_path))}), encoding="utf-8")
    out = tmp_path / "summary.md"
    assert e4_chapter.main(["--search", str(search), "--chapter", str(chapter), "--config", str(config),
                            "--out", str(out), "--no-phone"]) == 0
    assert out.read_text(encoding="utf-8").startswith("# E4: the whole chapter against search")
    assert e4_chapter.main(["--search", str(tmp_path / "nope"), "--chapter", str(chapter), "--config", str(config),
                            "--out", str(out), "--no-phone"]) == 2
    assert "Error:" in capsys.readouterr().err


# ------------------------------------------------------------------------------------- the committed config and data
def test_the_committed_rule_names_the_two_variants_and_e4s_pinned_pieces():
    config = yaml.safe_load((REPO / "configs/eval_e4_chapter.yaml").read_text(encoding="utf-8"))
    variants = yaml.safe_load((REPO / "configs/eval_models.yaml").read_text(encoding="utf-8"))["variants"]
    e4 = yaml.safe_load((REPO / "configs/eval_e4.yaml").read_text(encoding="utf-8"))
    assert set(config["variants"].values()) <= set(variants)
    assert variants[config["variants"]["chapter"]].get("routed_search") == "chapter"
    assert config["pieces_sha256"] == e4["pieces_sha256"][400]
    decision = config["decision"]
    assert (decision["metric"], decision["items"], decision["resamples"], decision["seed"]) == \
        ("must_include_coverage", "gold_evidence", 1000, 42)
    assert (config["phone"]["num_ctx"], config["phone"]["max_new_tokens"]) == (8192, 600)


@pytest.mark.skipif(not PIECES_400.is_file(), reason="the 400-token pieces aren't in git")
def test_every_core_qa_gold_passage_has_a_chapter_that_holds_it():
    """What row 169 checked before any run: 114 chapters, each holding its gold passage, 3 items with none."""
    from ota.eval.sets import read_items
    from ota.retrieval.search import read_pieces
    pieces = read_pieces(PIECES_400)
    items = read_items(REPO / "data/eval/core_qa.jsonl")
    found = chapters(items, pieces)
    assert len(found) == 114 and len(items) - len(found) == 3
    by_id = {p["chunk_id"]: p for p in pieces}
    for it in items:
        if it["id"] in found:
            gold = it["gold_evidence"][0]
            spans = [by_id[p["chunk_id"]] for p in found[it["id"]]]
            assert any(p["char_start"] <= gold["char_start"] and gold["char_end"] <= p["char_end"] or
                       p["char_start"] < gold["char_end"] and p["char_end"] > gold["char_start"] for p in spans)
            assert 1 <= len(spans) <= 16
