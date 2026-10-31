import copy
import shutil

import httpx
import ollama
import pytest
from transformers import AutoTokenizer

from ota import runs
from ota.agent import prompt
from ota.agent.backends import (OLLAMA_TOKENIZER, BackendError, FakeBackend, HFBackend, OllamaBackend, Turn, parse_tool_calls,
                                render)
from ota.eval import checks
from ota.tools import registry
from ota.training import sft_data

ONE_CALL = '<tool_call>\n{"name": "search_manuals", "arguments": {"query": "burn", "k": 3, "country": "MY"}}\n</tool_call>'
TWO_CALLS = ('<tool_call>\n{"name": "emergency_contacts", "arguments": {"country_code": "MY"}}\n</tool_call>\n'
             '<tool_call>\n{"name": "search_manuals", "arguments": {"query": "scald"}}\n</tool_call>')


def xml_call(name, **parameters):
    """A call as the chat templates of Qwen3.5 and LFM3 write it (project log row 85)."""
    written = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
    return f"<tool_call>\n<function={name}>\n{written}</function>\n</tool_call>"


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


def test_an_xml_call_is_read_with_the_types_the_tool_table_gives():
    written = ("<tool_call>\n<function=search_manuals>\n<parameter=query>\nburn\n</parameter>\n<parameter=k>\n3\n</parameter>\n"
               "<parameter=country>\nMY\n</parameter>\n</function>\n</tool_call>")
    text, calls = parse_tool_calls(written)
    assert text == "" and [(c.name, c.arguments, c.error) for c in calls] == \
        [("search_manuals", {"query": "burn", "k": 3, "country": "MY"}, None)]


def test_two_xml_calls_keep_their_order_and_the_text_around_them_is_separated():
    text, calls = parse_tool_calls("Let me look that up.\n" + xml_call("emergency_contacts", country_code="MY") + "\n\n"
                                   + xml_call("search_manuals", query="scald"))
    assert text == "Let me look that up." and [c.name for c in calls] == ["emergency_contacts", "search_manuals"]


def test_xml_numbers_and_lists_pass_the_tools_own_checks():
    """XML writes every value as text; the registry checks exact types, so "4" for people would be refused."""
    _, [water] = parse_tool_calls(xml_call("water_plan", hours=3.5, temp_c=30, exertion="high", people=4))
    assert water.arguments == {"hours": 3.5, "temp_c": 30, "exertion": "high", "people": 4}
    assert isinstance(water.arguments["people"], int) and registry.check_arguments("water_plan", water.arguments) is None
    _, [report] = parse_tool_calls(xml_call("casualty_report", treatment_given='["pressure", "a splint"]'))
    assert report.arguments == {"treatment_given": ["pressure", "a splint"]}


def test_xml_text_that_looks_like_a_number_stays_text():
    _, [call] = parse_tool_calls(xml_call("search_manuals", query="112"))
    assert call.arguments == {"query": "112"}


def test_xml_text_keeps_its_own_lines():
    _, [call] = parse_tool_calls(xml_call("search_manuals", query="first line\nsecond line"))
    assert call.arguments == {"query": "first line\nsecond line"}


def test_an_xml_value_of_the_wrong_kind_is_left_for_the_tool_to_refuse():
    _, [call] = parse_tool_calls(xml_call("heat_index", temp_c="hot", rh=80))
    assert call.error is None and call.arguments == {"temp_c": "hot", "rh": 80}
    assert "temp_c" in registry.check_arguments("heat_index", call.arguments)


def test_an_xml_call_to_a_tool_we_do_not_have_keeps_its_values_as_text():
    _, [call] = parse_tool_calls(xml_call("get_weather", days=3))
    assert (call.name, call.arguments, call.error) == ("get_weather", {"days": "3"}, None)


def test_an_xml_call_with_no_parameters_has_empty_arguments():
    _, [call] = parse_tool_calls("<tool_call>\n<function=search_manuals>\n</function>\n</tool_call>")
    assert (call.name, call.arguments, call.error) == ("search_manuals", {}, None)


@pytest.mark.parametrize("written, name", [
    ("<tool_call>\n<function=heat_index>\n<parameter=rh>\n80\n</parameter>\n</tool_call>", "heat_index"),  # no </function>
    ("<tool_call>\n<function=heat_index>\n<parameter=rh>\n80\n</function>\n</tool_call>", "heat_index"),  # no </parameter>
    ("<tool_call>\n<function=heat_index>\nhot and humid\n</function>\n</tool_call>", "heat_index"),  # text, no parameters
    ("<tool_call>\n<function=heat_index>\n<parameter=rh>\n80\n</parameter>\nand hot\n</function>\n</tool_call>", "heat_index"),
])
def test_a_broken_xml_call_keeps_its_name_and_is_never_run(written, name):
    _, [call] = parse_tool_calls(written)
    assert (call.name, call.arguments) == (name, None) and call.error and call.raw.startswith("<function=")


def test_a_cut_off_xml_block_names_its_function_and_the_text_before_it_survives():
    text, [call] = parse_tool_calls("I will check.\n<tool_call>\n<function=daylight>\n<parameter=lat>\n28")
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


def test_a_model_that_ships_code_is_refused_until_it_is_on_the_reviewed_list(custom_code_model_dir, monkeypatch):
    with pytest.raises(ValueError, match="trust_remote_code"):
        HFBackend(str(custom_code_model_dir), max_new_tokens=4, device="cpu")
    monkeypatch.setitem(runs.REVIEWED_CODE, str(custom_code_model_dir), "main")
    backend = HFBackend(str(custom_code_model_dir), max_new_tokens=4, device="cpu")
    assert type(backend.model).__name__ == "CustomForCausalLM"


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


def test_ollama_stops_at_the_end_of_turn_of_the_tokenizer_it_renders_with(tiny_tokenizer):
    """Granite's turns end in <|end_of_text|>, not Qwen3's <|im_end|>."""
    granite_style = copy.deepcopy(tiny_tokenizer)
    granite_style.eos_token = "<|end_of_text|>"
    fake = FakeOllama(response="Rest and drink water.<|end_of_text|>\n")
    turn = OllamaBackend("ota-granite4:q4", client=fake, tokenizer=granite_style).complete(USER)
    assert fake.requests[0]["options"]["stop"] == ["<|end_of_text|>"] and turn.raw_text == "Rest and drink water."


def test_ollama_reads_the_xml_calls_of_a_model_that_writes_them(tiny_tokenizer):
    fake = FakeOllama(response=xml_call("search_manuals", query="burn", k=3))
    turn = OllamaBackend("ota-qwen35:q4", client=fake, tokenizer=tiny_tokenizer).complete(USER)
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [("search_manuals", {"query": "burn", "k": 3})]


def test_ollama_down_and_a_missing_model_are_explained(tiny_tokenizer):
    with pytest.raises(BackendError, match="isn't running"):
        OllamaBackend("qwen3:1.7b", client=FakeOllama(error=httpx.ConnectError("refused")), tokenizer=tiny_tokenizer).complete(USER)
    with pytest.raises(BackendError, match="ollama pull qwen3:1.7b"):
        OllamaBackend("qwen3:1.7b", client=FakeOllama(error=ollama.ResponseError("model not found", 404)),
                      tokenizer=tiny_tokenizer).complete(USER)


def test_ollama_describes_the_tokenizer_it_renders_with(tiny_tokenizer):
    info = OllamaBackend("qwen3:1.7b", client=FakeOllama(), tokenizer=tiny_tokenizer).describe()
    assert info["ollama_model"] == "qwen3:1.7b" and info["num_ctx"] == "8192" and info["render"] == "raw, " + OLLAMA_TOKENIZER
