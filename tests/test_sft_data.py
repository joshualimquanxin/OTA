"""SFT conversations: the checks on each record, and how each assistant turn becomes a training example."""
import copy
import json

import pytest

from conftest import FIXTURES, SMOKE_DATA
from ota.training import sft_data

THINKING_OFF_PROMPT_END = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TOOL = {"type": "function", "function": {"name": "search_manuals", "description": "Search the manuals.",
                                         "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}
# system, user, a search_manuals call, its result, the final answer
CONVERSATION = {"id": "t-1", "tools": [TOOL], "messages": [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "search_manuals", "arguments": {"query": "q"}}}]},
    {"role": "tool", "name": "search_manuals", "content": "R"},
    {"role": "assistant", "content": "A."},
]}
TOOL_CALL_TARGET = '<tool_call>\n{"name": "search_manuals", "arguments": {"query": "q"}}\n</tool_call><|im_end|>'


# --- checks on the records ------------------------------------------------------------------------------


def test_smoke_files_pass_the_checks():
    train = sft_data.read_conversations(SMOKE_DATA / "sft_train.jsonl")
    val = sft_data.read_conversations(SMOKE_DATA / "sft_val.jsonl")
    assert (len(train), len(val)) == (20, 5)
    assert not {r["id"] for r in train} & {r["id"] for r in val}


def _final_answers(record):
    """(answer, chunk_ids returned by search_manuals before it) for each assistant reply that isn't a tool call."""
    seen = set()
    for message in record["messages"]:
        if message["role"] == "tool" and message.get("name") == "search_manuals":
            seen |= {chunk["chunk_id"] for chunk in json.loads(message["content"])}
        if message["role"] == "assistant" and not message.get("tool_calls"):
            yield json.loads(message["content"]), set(seen)


def test_smoke_answers_follow_the_answer_format():
    """docs/INTERFACES.md, "Answer": the shape the assistant produces, citing only extracts it was given."""
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        for record in sft_data.read_conversations(SMOKE_DATA / name):
            for answer, retrieved in _final_answers(record):
                where = record["id"]
                assert set(answer) == {"triage", "steps", "warnings", "citations", "evacuate", "casualty_report"}, where
                assert answer["triage"] in {"EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL"}, where
                assert answer["steps"] and all(isinstance(s, str) and s for s in answer["steps"]), where
                assert all(isinstance(w, str) and w for w in answer["warnings"]), where
                assert set(answer["citations"]) <= retrieved, where
                assert isinstance(answer["evacuate"]["recommended"], bool), where
                assert answer["evacuate"]["reason"], where
                assert answer["casualty_report"] is None, where


def test_smoke_emergency_numbers_are_the_checked_ones():
    checked = {"MY": {"emergency": "999"},
               "NP": {"police": "100", "tourist_police": "1144", "ambulance": "102"},
               "JP": {"police": "110", "fire_and_ambulance": "119"}}
    found = 0
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        for record in sft_data.read_conversations(SMOKE_DATA / name):
            for message in record["messages"]:
                if message["role"] == "tool" and message.get("name") == "emergency_contacts":
                    result = json.loads(message["content"])
                    assert result["numbers"] == checked[result["country"]], record["id"]
                    found += 1
    assert found == 6


def _messages(*roles_and_content):
    return json.dumps({"id": "bad", "messages": [{"role": r, "content": c} for r, c in roles_and_content]})


GOOD_LINE = _messages(("user", "Hi?"), ("assistant", "Hello."))
CALL = {"type": "function", "function": {"name": "search_manuals", "arguments": {"query": "q"}}}


@pytest.mark.parametrize("line, problem", [
    ('{"id": "bad", "messages": [', "not valid JSON"),
    ('{"id": "bad"}', "no messages"),
    (_messages(("user", "Hi?"), ("bot", "Hello.")), "unknown role 'bot'"),
    (_messages(("user", "Hi?"), ("system", "Be brief."), ("assistant", "Hello.")), "the system message must come first"),
    (_messages(("system", "Be brief."), ("assistant", "Hello.")), "must start with a user message"),
    (_messages(("user", ""), ("assistant", "Hello.")), "user message has no text"),
    (_messages(("user", "Hi?"), ("assistant", "")), "assistant turn is empty"),
    (_messages(("user", "Hi?"), ("tool", "R"), ("assistant", "Hello.")), "tool result with no tool call before it"),
    (_messages(("user", "Hi?"), ("assistant", "Hello."), ("user", "And?")), "must end with an assistant turn"),
    (_messages(("user", "Hi?"), ("assistant", "<think>\nhmm\n</think>\n\nHello.")), "contains <think>"),
    (json.dumps({"id": "bad", "messages": [
        {"role": "user", "content": "Hi?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "search_manuals", "arguments": '{"query": "q"}'}}]},
        {"role": "tool", "content": "R"}, {"role": "assistant", "content": "A."}]}),
     "arguments must be a JSON object"),
    (json.dumps({"id": "bad", "tools": "search_manuals", "messages": [
        {"role": "user", "content": "Hi?"}, {"role": "assistant", "content": "A."}]}), "tools must be a list"),
])
def test_bad_record_names_the_file_line_and_problem(tmp_path, line, problem):
    path = tmp_path / "bad.jsonl"
    path.write_text(GOOD_LINE + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(sft_data.DataError) as caught:
        sft_data.read_conversations(path)
    assert f"bad.jsonl:2: " in str(caught.value)
    assert problem in str(caught.value)


def test_good_tool_call_conversation_passes(tmp_path):
    path = tmp_path / "ok.jsonl"
    path.write_text(json.dumps(CONVERSATION) + "\n", encoding="utf-8")
    assert sft_data.read_conversations(path) == [CONVERSATION]


def test_empty_file_is_an_error(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(sft_data.DataError, match="no conversations"):
        sft_data.read_conversations(path)


# --- from a conversation to training examples (thinking off) ----------------------------------------------


def test_each_assistant_turn_is_one_example_with_thinking_off(tiny_tokenizer):
    turns = sft_data.render_turns(tiny_tokenizer, CONVERSATION)
    assert [target for _, target in turns] == [TOOL_CALL_TARGET, "A.<|im_end|>"]
    for prompt, _ in turns:
        assert prompt.endswith(THINKING_OFF_PROMPT_END)
    # Earlier turns appear as they will at answer time: the tool call without a think block, then its result.
    assert ('<|im_start|>assistant\n<tool_call>\n{"name": "search_manuals", "arguments": {"query": "q"}}\n'
            '</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nR\n</tool_response><|im_end|>\n') in turns[1][0]


def test_only_the_assistant_turn_counts_towards_the_loss(tiny_tokenizer):
    examples, dropped = sft_data.build_examples(tiny_tokenizer, [CONVERSATION], max_length=4096)
    assert dropped == 0
    trained = []
    for example in examples:
        assert len(example["input_ids"]) == len(example["completion_mask"])
        ids = [t for t, m in zip(example["input_ids"], example["completion_mask"]) if m]
        context = [t for t, m in zip(example["input_ids"], example["completion_mask"]) if not m]
        trained.append(tiny_tokenizer.decode(ids))
        assert tiny_tokenizer.decode(context).endswith(THINKING_OFF_PROMPT_END)
        assert example["completion_mask"] == sorted(example["completion_mask"])  # context first, then the turn
    assert trained == [TOOL_CALL_TARGET, "A.<|im_end|>"]


def test_too_long_examples_are_dropped_not_cut(tiny_tokenizer):
    examples, dropped = sft_data.build_examples(tiny_tokenizer, [CONVERSATION], max_length=10)
    assert (examples, dropped) == ([], 2)


# Short stand-ins for two other bases (project log row 83): how each ends a prompt and writes an assistant turn.
LFM3_STYLE = ("{% set enable_thinking = enable_thinking | default(true) %}"
              "{% for m in messages %}<|im_start|>{{ m.role }}\n"
              "{% if m.role == 'assistant' %}<think></think>{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}"
              "{% if add_generation_prompt %}<|im_start|>assistant\n"
              "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}{% endif %}")
GRANITE_STYLE = ("{% for m in messages %}<|start_of_role|>{{ m.role }}<|end_of_role|>{{ m.content }}<|end_of_text|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|start_of_role|>assistant<|end_of_role|>{% endif %}")


def _with_template(tokenizer, template, eos_token=None):
    """A copy of the tiny tokenizer with another base's chat template and, if it differs, its end-of-turn token."""
    tokenizer = copy.deepcopy(tokenizer)
    tokenizer.chat_template = template
    if eos_token:
        tokenizer.eos_token = eos_token
    return tokenizer


def _ending_with(ending):
    return ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n" + ending + "{% endif %}")


def test_thinking_off_check_accepts_qwen3s_template(tiny_tokenizer):
    assert sft_data.check_thinking_off(tiny_tokenizer) is True


def test_thinking_off_check_accepts_lfm3s_empty_block_with_no_whitespace(tiny_tokenizer):
    assert sft_data.check_thinking_off(_with_template(tiny_tokenizer, LFM3_STYLE)) is True


def test_thinking_off_check_finds_nothing_to_turn_off_in_a_granite_style_template(tiny_tokenizer):
    assert sft_data.check_thinking_off(_with_template(tiny_tokenizer, GRANITE_STYLE)) is False


@pytest.mark.parametrize("ending", ["<think></think>", "<think>\n\n</think>\n\n", "<think>\n</think>\n", "<think> </think>"])
def test_thinking_off_check_accepts_an_empty_block_whatever_its_whitespace(tiny_tokenizer, ending):
    assert sft_data.check_thinking_off(_with_template(tiny_tokenizer, _ending_with(ending))) is True


@pytest.mark.parametrize("ending", [
    "<think>",                   # thinking left on: the open tag LFM3 writes when the switch is true
    "<think>\n",
    "<think>Let me see.</think>",  # reasoning left in the block
    "<think></think>Sure, ",     # an empty block, then the template starts the answer itself
    "</think>",
    "Think step by step.",       # no tags, but the template does talk about thinking
])
def test_thinking_off_check_rejects_anything_but_an_empty_block_once_the_template_mentions_thinking(tiny_tokenizer, ending):
    with pytest.raises(sft_data.DataError, match="empty think block"):
        sft_data.check_thinking_off(_with_template(tiny_tokenizer, _ending_with(ending)))


def test_thinking_off_check_rejects_a_template_whose_switch_was_ignored(tiny_tokenizer):
    """Its prompt ends with no think tag, exactly as Granite's does, but this model would think: Qwen3's template
    with thinking on writes nothing here either, and the model opens the block itself."""
    ignored = tiny_tokenizer.chat_template.replace("enable_thinking", "no_such_flag")
    prompt = _with_template(tiny_tokenizer, ignored).apply_chat_template(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    assert prompt.endswith("<|im_start|>assistant\n")
    with pytest.raises(sft_data.DataError, match="empty think block"):
        sft_data.check_thinking_off(_with_template(tiny_tokenizer, ignored))


@pytest.mark.parametrize("template, eos_token, prompt_end", [
    (LFM3_STYLE, "<|im_end|>", "<|im_start|>assistant\n<think></think>"),
    (GRANITE_STYLE, "<|end_of_text|>", "<|start_of_role|>assistant<|end_of_role|>"),
])
def test_other_bases_train_the_answer_alone_up_to_their_own_end_of_turn(tiny_tokenizer, template, eos_token, prompt_end):
    record = {"id": "t-2", "messages": [{"role": "user", "content": "Hi?"}, {"role": "assistant", "content": "A."}]}
    [(prompt, target)] = sft_data.render_turns(_with_template(tiny_tokenizer, template, eos_token), record)
    assert prompt.endswith(prompt_end) and target == "A." + eos_token


# --- the real Qwen3 tokenizer (skipped when it isn't cached) ----------------------------------------------


def test_test_template_is_qwen3s_real_one(qwen3_tokenizer):
    assert (FIXTURES / "qwen3_chat_template.jinja").read_text(encoding="utf-8") == qwen3_tokenizer.chat_template


def test_every_smoke_example_fits_and_trains_only_assistant_text(qwen3_tokenizer):
    for name, expected in (("sft_train.jsonl", 42), ("sft_val.jsonl", 11)):
        records = sft_data.read_conversations(SMOKE_DATA / name)
        examples, dropped = sft_data.build_examples(qwen3_tokenizer, records, max_length=2048)
        assert (len(examples), dropped) == (expected, 0)
        for example in examples:
            ids = [t for t, m in zip(example["input_ids"], example["completion_mask"]) if m]
            target = qwen3_tokenizer.decode(ids)
            assert target.endswith("<|im_end|>") and target.count("<|im_end|>") == 1
            assert "<think>" not in target and "<|im_start|>" not in target
