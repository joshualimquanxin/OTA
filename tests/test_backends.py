import shutil

import httpx
import ollama
import pytest
from transformers import AutoTokenizer

from ota.agent import prompt
from ota.agent.backends import (OLLAMA_TOKENIZER, BackendError, FakeBackend, HFBackend, OllamaBackend, Turn, parse_tool_calls,
                                render)
from ota.eval import checks
from ota.training import sft_data

ONE_CALL = '<tool_call>\n{"name": "search_manuals", "arguments": {"query": "burn", "k": 3, "country": "MY"}}\n</tool_call>'
TWO_CALLS = ('<tool_call>\n{"name": "emergency_contacts", "arguments": {"country_code": "MY"}}\n</tool_call>\n'
             '<tool_call>\n{"name": "search_manuals", "arguments": {"query": "scald"}}\n</tool_call>')


def test_one_call_is_read_and_leaves_no_text():
    text, calls = parse_tool_calls(ONE_CALL)
    assert text == "" and [(c.name, c.arguments, c.error) for c in calls] == \
        [("search_manuals", {"query": "burn", "k": 3, "country": "MY"}, None)]


def test_two_calls_keep_their_order():
    assert [c.name for c in parse_tool_calls(TWO_CALLS)[1]] == ["emergency_contacts", "search_manuals"]


def test_text_around_a_call_and_an_empty_think_block_are_separated_from_it():
    text, calls = parse_tool_calls("<think>\n\n</think>\n\nLet me look that up.\n" + ONE_CALL)
    assert text == "Let me look that up." and len(calls) == 1


def test_arguments_written_as_a_json_string_are_still_read():
    _, [call] = parse_tool_calls('<tool_call>{"name": "heat_index", "arguments": "{\\"temp_c\\": 33, \\"rh\\": 80}"}</tool_call>')
    assert call.arguments == {"temp_c": 33, "rh": 80}


def test_broken_json_keeps_the_name_it_can_read():
    _, [call] = parse_tool_calls('<tool_call>\n{"name": "heat_index", "arguments": {"temp_c": 33, }\n</tool_call>')
    assert (call.name, call.arguments) == ("heat_index", None) and "isn't valid JSON" in call.error and call.raw.startswith('{"name"')


def test_a_block_with_no_readable_name_has_none():
    _, [call] = parse_tool_calls("<tool_call>\nheat index please\n</tool_call>")
    assert call.name is None and call.arguments is None and call.error


def test_a_cut_off_block_is_one_broken_call_and_the_text_before_it_survives():
    text, [call] = parse_tool_calls('I will check.\n<tool_call>\n{"name": "daylight", "arguments": {"lat": 28')
    assert text == "I will check." and call.name == "daylight" and call.error == "the tool call was cut off"


def test_the_fake_backend_searches_then_answers_with_a_citation():
    fake = FakeBackend()
    first = fake.complete([{"role": "user", "content": "Trip details: x.\n\nMy friend was bitten by a snake"}])
    assert first.tool_calls[0].name == "search_manuals" and first.tool_calls[0].arguments["query"].startswith("My friend")
    reply = prompt.tool_result(prompt.search_view([{"chunk_id": "ifrc2025_s05_c03", "title": "t", "section": "s", "text": "x"}]))
    second = fake.complete([{"role": "tool", "name": "search_manuals", "content": reply}])
    assert checks.parse_answer(second.text)["citations"] == ["ifrc2025_s05_c03"] and second.tool_calls == []
    assert len(fake.seen) == 2 and (second.prompt_tokens, second.completion_tokens) == (100, 20)


def test_a_scripted_fake_pops_its_turns_then_complains():
    fake = FakeBackend([Turn(text="hi", raw_text="hi", tool_calls=[])])
    assert fake.complete([]).text == "hi"
    with pytest.raises(BackendError, match="ran out"):
        fake.complete([])


def test_seen_keeps_what_each_call_received_even_if_the_caller_keeps_growing_its_list():
    fake = FakeBackend()
    messages = [{"role": "user", "content": "A snake bite"}]
    fake.complete(messages)
    messages.append({"role": "tool", "name": "search_manuals", "content": "[]"})
    messages[0]["content"] = "changed"
    fake.complete(messages)
    assert len(fake.seen[0]) == 1 and fake.seen[0][0]["content"] == "A snake bite" and len(fake.seen[1]) == 2


def test_the_hf_backend_renders_with_the_tools_and_thinking_off(tiny_model_dir):
    backend = HFBackend(str(tiny_model_dir), max_new_tokens=8, device="cpu")
    text = backend.render([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert text.endswith(sft_data.THINKING_OFF) and "<tools>" in text and '"name": "search_manuals"' in text


def test_the_hf_backend_returns_a_turn_of_the_right_shape(tiny_model_dir):
    backend = HFBackend(str(tiny_model_dir), max_new_tokens=8, device="cpu")
    turn = backend.complete([{"role": "user", "content": "Hi"}])
    assert isinstance(turn, Turn) and 0 < turn.completion_tokens <= 8 and turn.prompt_tokens > 0
    assert "<|im_end|>" not in turn.raw_text and turn.gen_s is None  # HF's wall time includes reading the prompt


def test_the_thinking_switch_is_left_out_when_the_template_has_none(tiny_model_dir, tmp_path):
    copy = tmp_path / "no-think"
    shutil.copytree(tiny_model_dir, copy)
    tokenizer = AutoTokenizer.from_pretrained(copy)
    tokenizer.chat_template = tokenizer.chat_template.replace("enable_thinking", "no_such_flag")
    tokenizer.save_pretrained(copy)
    assert "enable_thinking" not in (AutoTokenizer.from_pretrained(copy).chat_template or "")
    backend = HFBackend(str(copy), max_new_tokens=4, device="cpu")
    assert backend.thinking_switch is False and not backend.render([{"role": "user", "content": "U"}]).endswith(sft_data.THINKING_OFF)


def test_a_model_that_is_not_cached_says_how_to_download_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(BackendError, match="Download a Hugging Face model"):
        HFBackend("Qwen/No-Such-Model-1B", device="cpu")


def test_the_hf_backend_describes_its_model_and_adapter(tiny_model_dir):
    info = HFBackend(str(tiny_model_dir), max_new_tokens=4, device="cpu").describe()
    assert info["adapter"] == "none" and info["thinking_switch"] == "True" and info["model"] == str(tiny_model_dir)


class FakeOllama:
    """Stands in for ollama.Client: records each generate request and answers with a real GenerateResponse."""

    def __init__(self, *, response=ONE_CALL, error=None, **numbers):
        self.reply = {"prompt_eval_count": 3000, "prompt_eval_duration": 2_000_000_000, "eval_count": 200,
                      "eval_duration": 10_000_000_000, "done_reason": "stop", **numbers}
        self.response = response
        self.error = error
        self.requests: list[dict] = []

    def generate(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return ollama.GenerateResponse(model=request["model"], created_at="", done=True, response=self.response, **self.reply)


USER = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


def test_ollama_gets_the_training_render_in_raw_mode(tiny_tokenizer):
    """Ollama's own chat template isn't what the model was trained on: with the stock qwen3:1.7b it garbled
    the tool list into a Go struct, added a /no_think marker, merged the calls into one block and made each
    tool reply a user turn, 2,748 tokens for a prompt the training render makes 3,037 (30 Oct; debug log).
    So the backend renders the prompt itself, exactly as training did, and sends it in raw mode."""
    fake = FakeOllama()
    OllamaBackend("qwen3:1.7b", client=fake, tokenizer=tiny_tokenizer).complete(USER)
    [request] = fake.requests
    assert request["raw"] is True and request["model"] == "qwen3:1.7b"
    assert request["prompt"] == render(tiny_tokenizer, USER) and request["prompt"].endswith(sft_data.THINKING_OFF)
    assert request["options"] == {"temperature": 0.0, "num_ctx": 8192, "num_predict": 600, "stop": ["<|im_end|>"]}
    assert not {"messages", "tools", "think", "template", "system"} & set(request)


def test_the_reply_gives_the_calls_the_timings_and_the_truncation_flag(tiny_tokenizer):
    turn = OllamaBackend("qwen3:1.7b", client=FakeOllama(), tokenizer=tiny_tokenizer).complete(USER)
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [("search_manuals", {"query": "burn", "k": 3, "country": "MY"})]
    assert turn.text == "" and turn.raw_text == ONE_CALL
    assert (turn.prompt_tokens, turn.completion_tokens, turn.ttft_s, turn.gen_s, turn.truncated) == (3000, 200, 2.0, 10.0, False)
    full = OllamaBackend("qwen3:1.7b", client=FakeOllama(prompt_eval_count=8192), tokenizer=tiny_tokenizer).complete(USER)
    assert full.truncated is True


def test_ollama_down_and_a_missing_model_are_explained(tiny_tokenizer):
    with pytest.raises(BackendError, match="isn't running"):
        OllamaBackend("qwen3:1.7b", client=FakeOllama(error=httpx.ConnectError("refused")), tokenizer=tiny_tokenizer).complete(USER)
    with pytest.raises(BackendError, match="ollama pull qwen3:1.7b"):
        OllamaBackend("qwen3:1.7b", client=FakeOllama(error=ollama.ResponseError("model not found", 404)),
                      tokenizer=tiny_tokenizer).complete(USER)


def test_ollama_describes_the_tokenizer_it_renders_with(tiny_tokenizer):
    info = OllamaBackend("qwen3:1.7b", client=FakeOllama(), tokenizer=tiny_tokenizer).describe()
    assert info["ollama_model"] == "qwen3:1.7b" and info["num_ctx"] == "8192" and info["render"] == "raw, " + OLLAMA_TOKENIZER
