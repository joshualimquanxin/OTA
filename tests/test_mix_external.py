"""The external tool-calling mix (project log row 68): Hermes function-calling and When2Call rows
read from their downloaded files, converted into our conversation shape, filtered, sampled with a
seed and mixed into the training split only."""
import csv
import json
import math

import pytest

from conftest import FakeGroq
from ota.agent import prompt
from ota.training import make_sft_data as gen
from ota.training import mix_external as mix
from ota.training import sft_data
from ota.training.teacher import Teacher
from test_make_sft_data import make_config, scenarios

# --------------------------------------------------------------------- handmade raw rows
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
STOCK = {"type": "function", "function": {"name": "get_stock_price", "description": "A company's share price.",
         "parameters": {"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]}}}
FC_HEAD = ("You are a function calling AI model. You are provided with function signatures within <tools> </tools> "
           "XML tags. You may call one or more functions to assist with the user query. Don't make assumptions about "
           "what values to plug into functions.")
FC_TAIL = ("For each function call return a json object with function name and arguments within <tool_call> "
           "</tool_call> tags with the following schema:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
           "<args-dict>}\n</tool_call>\n")
GLAIVE_HEAD = ("You are a function calling AI model. You are provided with function signatures within <tools></tools> "
               "XML tags.You may call one or more functions to assist with the user query. Don't make assumptions "
               "about what values to plug into functions.Here are the available tools:")
GLAIVE_TAIL = ("Use the following pydantic model json schema for each tool call you will make: {'title': "
               "'FunctionCall', 'type': 'object'}For each function call return a json object with function name and "
               "arguments within <tool_call></tool_call> XML tags as follows:\n<tool_call>\n{tool_call}\n</tool_call>")
NO_TOOLS = "You are a helpful assistant, with no access to external functions."


def call(name, **arguments):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def response(name, **content):
    return f"<tool_response>\n{json.dumps({'name': name, 'content': content})}\n</tool_response>"


def hermes_row(row_id, tools, turns, glaive=False, system=None):
    """A row as the Hermes files have it: ShareGPT turns with the tools in the system prompt and in a field."""
    if system is None:
        block = f"<tools>\n{json.dumps(tools)}\n</tools>"
        system = f"{GLAIVE_HEAD}{block}{GLAIVE_TAIL}" if glaive else f"{FC_HEAD}\n{block}\n{FC_TAIL}"
    conversations = [{"from": "system", "value": system}] + [{"from": who, "value": text} for who, text in turns]
    return {"id": row_id, "conversations": conversations, "tools": json.dumps(tools), "category": "Web APIs",
            "subcategory": "Weather", "task": "Forecasts"}


ASK = "Weather in Oslo and the Apple price?"
ROW_A = hermes_row("fc-a", [WEATHER, STOCK], [
    ("human", ASK),
    ("gpt", call("get_weather", city="Oslo") + "\n" + call("get_stock_price", company="Apple") + "\n"),
    ("tool", response("get_weather", temp_c=4) + "\n" + response("get_stock_price", price=150)),
    ("gpt", "It is 4 C in Oslo and Apple is at 150.")])
ROW_B = hermes_row("fc-b", [WEATHER], [  # ends on the tool's reply
    ("human", "Weather in Bergen?"), ("gpt", call("get_weather", city="Bergen")), ("tool", response("get_weather", temp_c=9))])
ROW_C = hermes_row("fc-c", [WEATHER], [  # the call is Python text, not JSON (the extraction rows)
    ("human", "Weather in Tromso and Narvik?"),
    ("gpt", "<tool_call>\n{\"arguments\": {\"city\": ['Tromso', 'Narvik']}, \"name\": \"get_weather\"}\n</tool_call>")])
ROW_D = hermes_row("fc-d", [WEATHER], [
    ("human", "Weather in Alta?"), ("gpt", "<think>\nLook it up.\n</think>\n" + call("get_weather", city="Alta"))])
ROW_E = hermes_row("fc-e", [WEATHER], [  # a tool reply before any call
    ("human", "Weather in Bodo?"), ("tool", response("get_weather", temp_c=7)), ("gpt", "It is 7 C.")])
ROW_UNKNOWN = hermes_row("fc-u", [WEATHER], [("human", "Book a flight to Oslo."), ("gpt", call("book_flight", to="Oslo"))])
ROW_BAD_ARGS = hermes_row("fc-g", [WEATHER], [
    ("human", "Weather in Oslo?"), ("gpt", "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \"Oslo\"}\n</tool_call>")])
ROW_NO_RESPONSE = hermes_row("fc-r", [WEATHER], [
    ("human", "Weather in Oslo?"), ("gpt", call("get_weather", city="Oslo")), ("tool", "temp_c 4"), ("gpt", "4 C.")])
ROW_BAD_REPLY = hermes_row("fc-q", [WEATHER], [
    ("human", "Weather in Oslo?"), ("gpt", call("get_weather", city="Oslo")),
    ("tool", "<tool_response>\ntemp_c 4\n</tool_response>"), ("gpt", "4 C.")])
ROW_NO_SYSTEM = {**hermes_row("fc-s", [WEATHER], [("human", "Weather?"), ("gpt", call("get_weather", city="Oslo"))])}
ROW_NO_SYSTEM["conversations"] = ROW_NO_SYSTEM["conversations"][1:]
ROW_BAD_TOOLS = {**ROW_A, "id": "fc-t", "tools": "[not json"}

OPENING = "Hi, can you tell me the current stock price of Apple?"
ROW_F = hermes_row("gl-f", [STOCK], [
    ("human", OPENING), ("gpt", call("get_stock_price", company="Apple")), ("tool", response("get_stock_price", price=150)),
    ("gpt", "Apple is at $150."), ("human", "And Microsoft?"), ("gpt", call("get_stock_price", company="Microsoft")),
    ("tool", response("get_stock_price", price=210)), ("gpt", "Microsoft is at $210."), ("human", "Thanks!"),
    ("gpt", "You're welcome!")], glaive=True)
ROW_G = {**hermes_row("gl-g", None, [("human", "Write a poem about rain."), ("gpt", "Rain falls."), ("human", "Shorter."),
                                     ("gpt", "Rain.")], system=NO_TOOLS), "tools": "null"}
ROW_H = hermes_row("gl-h", [STOCK], [  # ends on the user's turn
    ("human", "Price of Tesla?"), ("gpt", call("get_stock_price", company="Tesla")), ("tool", response("get_stock_price", price=250)),
    ("gpt", "Tesla is at $250."), ("human", "Thanks, bye.")], glaive=True)
ROW_I = hermes_row("gl-i", [STOCK], [  # the same opening as ROW_F
    ("human", OPENING), ("gpt", call("get_stock_price", company="Apple")), ("tool", response("get_stock_price", price=151)),
    ("gpt", "Apple is at $151.")], glaive=True)
ROW_K = hermes_row("gl-k", [STOCK], [  # a free-text reply before the first call
    ("human", "Hi, I need a share price."), ("gpt", "Sure, I can help with that. Which company?"), ("human", "Apple."),
    ("gpt", call("get_stock_price", company="Apple")), ("tool", response("get_stock_price", price=150)),
    ("gpt", "Apple is at $150.")], glaive=True)
ROW_J = hermes_row("gl-j", [WEATHER], [
    ("human", "Is it raining in Oslo?"), ("gpt", call("get_weather", city="Oslo")), ("tool", response("get_weather", rain=True)),
    ("gpt", "Yes, it is raining in Oslo.")], glaive=True)


def when2call_tool(name, **properties):
    return json.dumps({"name": name, "description": f"{name} looks things up.", "parameters": {
        "type": "dict", "properties": properties, "required": list(properties)}})


EV = when2call_tool("ev_stations", region={"type": "str", "description": "Region code."},
                    radius={"type": "int, optional", "description": "Km.", "default": "1"},
                    ids={"type": "List[int]", "description": "Ids."})
TEST_QUESTION = "What are the trending topics in Oslo today?"


def sft_row(user, reply, tools=(EV,)):
    return {"tools": list(tools), "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]}


def pref_row(user, chosen, tools=(EV,)):
    return {"tools": list(tools), "messages": [{"role": "user", "content": user}],
            "chosen_response": {"role": "assistant", "content": chosen},
            "rejected_response": {"role": "assistant", "content": "To proceed, which region?"}}


TOOLCALL = '<TOOLCALL>[{"name": "ev_stations", "arguments": {"region": "us", "radius": 2, "ids": [1, 2]}}]</TOOLCALL>'
SFT_ROWS = [
    sft_row("Find the latest football scores.", "Apologies, but I'm unable to provide real-time sports results."),
    sft_row("Translate hello into Norwegian.", "Apologies, I'm unable to translate text.", tools=()),
    sft_row("Find EV stations near me.", "To provide the stations, could you please specify the region?"),
    sft_row("Fetch the next page.", "To proceed, I need to know which page number you'd like to fetch. Please provide the page number."),
    sft_row(TEST_QUESTION, "Apologies, but I'm unable to provide real-time information."),
    sft_row("Order a pizza for me.", "I'm sorry, but I can't place orders."),
]
PREF_ROWS = [
    pref_row("EV stations in region us within 2 km, ids 1 and 2.", TOOLCALL),
    pref_row("Charging points in region ca, ids 3 and 4.",
             '<TOOLCALL>[{"name": "ev_stations", "arguments": {"region": "ca", "ids": [3, 4]}}]</TOOLCALL>'),
    pref_row("What is the capital of Norway?", "Apologies, I'm unable to answer general knowledge questions."),
]
TEST_ROWS = [{"uuid": "t-1", "question": TEST_QUESTION, "correct_answer": "cannot_answer", "tools": [EV]}]


def hermes_dir(tmp_path, func_calling=(), glaive=(), extra_files=()):
    folder = tmp_path / "hermes"
    folder.mkdir(exist_ok=True)
    (folder / "func-calling.json").write_text(json.dumps(list(func_calling)), encoding="utf-8")
    (folder / "glaive-function-calling-5k.json").write_text(json.dumps(list(glaive)), encoding="utf-8")
    for name, rows in extra_files:
        (folder / name).write_text(json.dumps(list(rows)), encoding="utf-8")
    return folder


def when2call_dir(tmp_path, sft=SFT_ROWS, pref=PREF_ROWS, test=TEST_ROWS):
    folder = tmp_path / "when2call"
    (folder / "train").mkdir(parents=True, exist_ok=True)
    (folder / "test").mkdir(exist_ok=True)
    for name, rows in (("train/when2call_train_sft.jsonl", sft), ("train/when2call_train_pref.jsonl", pref),
                       ("test/when2call_test_mcq.jsonl", test), ("test/when2call_test_llm_judge.jsonl", test[:0])):
        (folder / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return folder


def external(tmp_path, hermes=None, when2call=None, keep="first_call"):
    """The config's external block for the fixture folders, with counts per subset and category."""
    block = {}
    if hermes is not None:
        block["hermes"] = {"dir": (tmp_path / "hermes").as_posix(), "revision": "abc123", "counts": hermes, "keep": keep}
    if when2call is not None:
        block["when2call"] = {"dir": (tmp_path / "when2call").as_posix(), "revision": "def456", "counts": when2call}
    return block


def turns(record):
    return mix.turn_counts(record["messages"])


# --------------------------------------------------------------------- Hermes conversion
def test_a_hermes_conversation_becomes_a_record_in_our_shape():
    record, reason = mix.convert_hermes(ROW_A, "func_calling")
    assert reason is None
    assert record["id"] == "hermes-func_calling-fc-a" and record["tools"] == [WEATHER, STOCK]
    assert record["messages"] == [
        {"role": "system", "content": FC_HEAD},
        {"role": "user", "content": ASK},
        {"role": "assistant", "content": "", "tool_calls": [prompt.tool_call("get_weather", {"city": "Oslo"}),
                                                            prompt.tool_call("get_stock_price", {"company": "Apple"})]},
        {"role": "tool", "name": "get_weather", "content": json.dumps({"name": "get_weather", "content": {"temp_c": 4}})},
        {"role": "tool", "name": "get_stock_price", "content": json.dumps({"name": "get_stock_price", "content": {"price": 150}})},
        {"role": "assistant", "content": "It is 4 C in Oslo and Apple is at 150."},
    ]
    assert sft_data.problem(record) is None
    assert record["meta"] == {"kind": "hermes", "subset": "func_calling", "source_id": "fc-a", "category": "Web APIs"}
    assert turns(record) == {"call": 1, "text_after_tool": 1, "text_no_tool": 0}


def test_glaives_system_prompt_keeps_its_sentence_and_loses_the_tool_block_and_its_instructions():
    record, reason = mix.convert_hermes(ROW_F, "glaive")
    assert reason is None
    assert record["messages"][0]["content"] == GLAIVE_HEAD.removesuffix("Here are the available tools:")
    assert "get_stock_price" not in record["messages"][0]["content"] and "pydantic" not in record["messages"][0]["content"]


@pytest.mark.parametrize("row, reason", [
    (ROW_C, "a tool call isn't JSON"),
    (ROW_D, "a reply has a reasoning block"),
    (ROW_E, "not a valid conversation: message 3: tool result with no tool call before it"),
    (ROW_G, "no tool call"),
    (ROW_UNKNOWN, "a tool call names a tool that isn't in the list"),
    (ROW_BAD_ARGS, "a tool call's arguments aren't an object"),
    (ROW_NO_RESPONSE, "a tool turn has no tool_response"),
    (ROW_BAD_REPLY, "a tool reply isn't JSON"),
    (ROW_NO_SYSTEM, "no system message"),
    (ROW_BAD_TOOLS, "the tool list isn't JSON"),
])
def test_a_hermes_row_that_cant_be_used_is_left_out_with_the_reason(row, reason):
    assert mix.convert_hermes(row, "func_calling") == (None, reason)


def test_trailing_tool_and_user_turns_are_cut_so_the_record_ends_on_a_reply():
    record, _ = mix.convert_hermes(ROW_B, "func_calling")
    assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
    assert record["messages"][-1]["tool_calls"] == [prompt.tool_call("get_weather", {"city": "Bergen"})]
    record, _ = mix.convert_hermes(ROW_H, "glaive")
    assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert record["messages"][-1]["content"] == "Tesla is at $250."


def test_the_keep_rule_cuts_after_the_first_or_the_last_call_or_keeps_every_turn():
    record, _ = mix.convert_hermes(ROW_F, "glaive")
    whole = record["messages"]
    assert mix.keep_turns(whole, "whole") == whole and len(whole) == 11
    first = mix.keep_turns(whole, "first_call")
    assert first == whole[:3] and mix.turn_counts(first) == {"call": 1, "text_after_tool": 0, "text_no_tool": 0}
    last = mix.keep_turns(whole, "last_call")
    assert last == whole[:7] and mix.turn_counts(last) == {"call": 2, "text_after_tool": 1, "text_no_tool": 0}
    assert mix.turn_counts(whole) == {"call": 2, "text_after_tool": 2, "text_no_tool": 1}


def test_only_the_multi_turn_file_and_glaive_are_read(tmp_path):
    folder = hermes_dir(tmp_path, func_calling=[ROW_A], glaive=[ROW_F],
                        extra_files=[("func-calling-singleturn.json", [hermes_row("single", [WEATHER], [
                            ("human", "Weather in Oslo?"), ("gpt", call("get_weather", city="Oslo"))])])])
    rows = mix.read_hermes(folder)
    assert {subset: [row["id"] for row in subset_rows] for subset, subset_rows in rows.items()} == {
        "func_calling": ["fc-a"], "glaive": ["gl-f"]}


# --------------------------------------------------------------------- When2Call conversion
@pytest.mark.parametrize("reply, category", [
    (TOOLCALL, "tool_call"),
    ("Apologies, but I'm unable to provide real-time information.", "cannot_answer"),
    ("I'm sorry, but I can't place orders.", "cannot_answer"),
    ("I apologize, but that is beyond what I can do.", "cannot_answer"),
    ("To provide the stations, could you please specify the region?", "request_for_info"),
    ("To proceed, I need to know which page number you'd like. Please provide the page number.", "request_for_info"),
    ("The capital of Norway is Oslo.", "direct"),
])
def test_a_when2call_reply_is_categorised_from_its_text(reply, category):
    assert mix.category(reply) == category


def test_a_when2call_row_becomes_a_record_with_the_tools_wrapped_and_their_types_mapped(tmp_path):
    rows = mix.read_when2call(when2call_dir(tmp_path))
    [row] = [row for row in rows if row["file"] == "pref" and row["line"] == 1]
    record, reason = mix.convert_when2call(row)
    assert reason is None
    assert record["id"] == "when2call-pref-1"
    assert record["tools"] == [{"type": "function", "function": {
        "name": "ev_stations", "description": "ev_stations looks things up.", "parameters": {
            "type": "object", "properties": {"region": {"type": "string", "description": "Region code."},
                                             "radius": {"type": "integer", "description": "Km.", "default": "1"},
                                             "ids": {"type": "array", "description": "Ids."}},
            "required": ["region", "radius", "ids"]}}}]
    assert record["messages"] == [
        {"role": "user", "content": "EV stations in region us within 2 km, ids 1 and 2."},
        {"role": "assistant", "content": "", "tool_calls": [
            prompt.tool_call("ev_stations", {"region": "us", "radius": 2, "ids": [1, 2]})]}]
    assert sft_data.problem(record) is None
    assert record["meta"] == {"kind": "when2call", "category": "tool_call", "file": "pref", "source_id": 1}


def test_a_when2call_refusal_keeps_its_words_and_needs_tools_to_decline(tmp_path):
    rows = {(row["file"], row["line"]): row for row in mix.read_when2call(when2call_dir(tmp_path))}
    record, reason = mix.convert_when2call(rows[("sft", 1)])
    assert reason is None and record["meta"]["category"] == "cannot_answer"
    assert record["messages"] == [{"role": "user", "content": "Find the latest football scores."},
                                  {"role": "assistant", "content": "Apologies, but I'm unable to provide real-time sports results."}]
    assert mix.convert_when2call(rows[("sft", 2)]) == (None, "no tools to decline")


@pytest.mark.parametrize("reply, tools, reason", [
    ("<TOOLCALL>not json</TOOLCALL>", [EV], "a tool call isn't JSON"),
    ('<TOOLCALL>[{"name": "teleport", "arguments": {}}]</TOOLCALL>', [EV], "a tool call names a tool that isn't in the list"),
    ('<TOOLCALL>[{"name": "ev_stations", "arguments": "us"}]</TOOLCALL>', [EV], "a tool call's arguments aren't an object"),
    (TOOLCALL, ["{not json"], "a tool isn't JSON"),
])
def test_a_when2call_row_that_cant_be_used_is_left_out_with_the_reason(reply, tools, reason):
    row = {"file": "pref", "line": 9, "tools": tools, "user": "EV stations in region us.", "reply": reply}
    assert mix.convert_when2call(row) == (None, reason)


def test_when2call_training_rows_come_from_the_two_training_files_only(tmp_path):
    rows = mix.read_when2call(when2call_dir(tmp_path))
    assert [(row["file"], row["line"]) for row in rows] == [("sft", n) for n in range(1, 7)] + [("pref", n) for n in range(1, 4)]
    assert all(set(row) == {"file", "line", "tools", "user", "reply"} for row in rows)
    assert mix.test_questions(when2call_dir(tmp_path)) == {mix.normal(TEST_QUESTION)}


def test_a_when2call_training_row_that_is_also_a_test_question_is_left_out(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path)
    when2call_dir(tmp_path)
    config = make_config(tmp_path, external=external(tmp_path, when2call={"cannot_answer": 10}))
    records, report = mix.sample(config, tiny_tokenizer, None)
    assert TEST_QUESTION not in {record["messages"][0]["content"] for record in records}
    assert report["when2call"]["in_test_split"] == 1 and report["when2call"]["test_questions"] == 1
    assert report["when2call"]["cannot_answer"]["unusable"] == {"no tools to decline": 1, "in When2Call's test split": 1}


# --------------------------------------------------------------------- sampling
def test_sampling_takes_the_counts_asked_from_a_seeded_shuffle(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, func_calling=[ROW_A, ROW_B, ROW_C, ROW_D, ROW_E], glaive=[ROW_F, ROW_G, ROW_H, ROW_J])
    when2call_dir(tmp_path)
    config = make_config(tmp_path, external=external(
        tmp_path, hermes={"func_calling": 2, "glaive": 2}, when2call={"tool_call": 1, "cannot_answer": 2}))
    records, report = mix.sample(config, tiny_tokenizer, None)
    kinds = [(r["meta"]["kind"], r["meta"].get("subset") or r["meta"].get("category")) for r in records]
    assert sorted(kinds) == [("hermes", "func_calling")] * 2 + [("hermes", "glaive")] * 2 + [
        ("when2call", "cannot_answer")] * 2 + [("when2call", "tool_call")]
    assert all(sft_data.problem(r) is None and r["meta"]["tokens"] > 0 for r in records)
    assert report["kept"] == 7 and report["examples"] == 7
    fc = report["hermes"]["func_calling"]
    assert fc == {"rows": 5, "usable": 2, "unusable": {"a tool call isn't JSON": 1, "a reply has a reasoning block": 1,
                  "not a valid conversation: message 3: tool result with no tool call before it": 1},
                  "asked": 2, "kept": 2, "walked": 2, "left_out": {}, "turns": {"call": 2, "text_after_tool": 0, "text_no_tool": 0}}
    assert report["hermes"]["revision"] == "abc123" and set(report["hermes"]["files"]) == {
        "func-calling.json", "glaive-function-calling-5k.json"}
    assert report["when2call"]["rows"] == {"sft": 6, "pref": 3}
    again, _ = mix.sample(config, tiny_tokenizer, None)
    assert [r["id"] for r in again] == [r["id"] for r in records]


def test_a_repeated_opening_is_taken_once(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, glaive=[ROW_F, ROW_I])
    when2call_dir(tmp_path)
    config = make_config(tmp_path, external=external(tmp_path, hermes={"glaive": 2}))
    records, report = mix.sample(config, tiny_tokenizer, None)
    assert len(records) == 1
    assert report["hermes"]["glaive"]["left_out"] == {"repeats a user message already taken": 1}
    assert (report["hermes"]["glaive"]["asked"], report["hermes"]["glaive"]["kept"], report["hermes"]["glaive"]["walked"]) == (2, 1, 2)


def test_a_message_too_close_to_a_test_or_triage_message_is_left_out(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, func_calling=[ROW_A, ROW_B])
    when2call_dir(tmp_path)
    config = make_config(tmp_path, external=external(tmp_path, hermes={"func_calling": 2}))
    records, report = mix.sample(config, tiny_tokenizer, gen.Overlap([("test", ASK)]))
    assert [r["id"] for r in records] == ["hermes-func_calling-fc-b"]
    assert report["hermes"]["func_calling"]["left_out"] == {"too close to a test or triage message": 1}


def test_a_record_longer_than_max_tokens_is_left_out(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, func_calling=[ROW_A])
    when2call_dir(tmp_path)
    config = make_config(tmp_path, max_tokens=50, external=external(tmp_path, hermes={"func_calling": 1}))
    records, report = mix.sample(config, tiny_tokenizer, None)
    assert records == [] and report["hermes"]["func_calling"]["left_out"] == {"longer than max_tokens (50)": 1}


def test_the_keep_rule_from_the_config_shapes_the_records(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, glaive=[ROW_F])
    when2call_dir(tmp_path)
    for keep, count in (("first_call", 1), ("last_call", 3), ("whole", 5)):
        config = make_config(tmp_path, external=external(tmp_path, hermes={"glaive": 1}, keep=keep))
        [record], report = mix.sample(config, tiny_tokenizer, None)
        assert sum(m["role"] == "assistant" for m in record["messages"]) == count
        assert report["examples"] == count and sum(record["meta"]["turns"].values()) == count


def test_under_first_call_a_conversation_whose_first_reply_is_free_text_is_left_out(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, glaive=[ROW_K])
    when2call_dir(tmp_path)
    config = make_config(tmp_path, external=external(tmp_path, hermes={"glaive": 1}, keep="first_call"))
    records, report = mix.sample(config, tiny_tokenizer, None)
    assert records == [] and report["hermes"]["glaive"]["unusable"] == {"a free-text reply before the first call": 1}
    assert report["hermes"]["glaive"]["usable"] == 0
    for keep in ("last_call", "whole"):
        config = make_config(tmp_path, external=external(tmp_path, hermes={"glaive": 1}, keep=keep))
        [record], _ = mix.sample(config, tiny_tokenizer, None)
        assert record["meta"]["turns"]["text_no_tool"] == 1


def test_a_trial_run_takes_a_tenth_of_each_count(tmp_path, tiny_tokenizer):
    hermes_dir(tmp_path, glaive=[ROW_F, ROW_H, ROW_J])
    when2call_dir(tmp_path)
    config = make_config(tmp_path, external=external(tmp_path, hermes={"glaive": 25}, when2call={"tool_call": 1}))
    records, report = mix.sample(config, tiny_tokenizer, None, limit=True)
    assert report["hermes"]["glaive"]["asked"] == math.ceil(25 / 10) == 3 and report["when2call"]["tool_call"]["asked"] == 1
    assert len(records) == 4


# --------------------------------------------------------------------- config
def test_without_an_external_block_nothing_is_mixed_in_and_no_folder_is_read(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path)
    assert config["external"]["hermes"]["counts"] == {"func_calling": 0, "glaive": 0}
    assert config["external"]["when2call"]["counts"] == {"tool_call": 0, "cannot_answer": 0, "request_for_info": 0}
    assert mix.sample(config, tiny_tokenizer, None) == ([], {"kept": 0, "examples": 0})


@pytest.mark.parametrize("block, problem", [
    ({"hermes": {"counts": {"nope": 1}}}, "unknown setting 'external.hermes.counts.nope'"),
    ({"hermes": {"dir": "x", "counts": {"glaive": -1}}}, "external.hermes.counts.glaive must be a whole number of 0 or more"),
    ({"hermes": {"counts": {"glaive": 1}}}, "external.hermes.dir is needed when its counts are above 0"),
    ({"hermes": {"dir": "x", "counts": {"glaive": 1}, "keep": "sometimes"}}, "external.hermes.keep must be first_call, last_call or whole"),
    ({"when2call": {"dir": "x", "counts": {"tool_call": 1}, "revision": 5}}, "external.when2call.revision must be text"),
])
def test_a_bad_external_setting_is_explained(tmp_path, block, problem):
    with pytest.raises(gen.ConfigError, match=problem):
        make_config(tmp_path, external=block)


def test_a_missing_folder_says_how_to_download_it(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, external={"hermes": {"dir": (tmp_path / "nowhere").as_posix(), "counts": {"glaive": 1}}})
    with pytest.raises(mix.MixError, match="isn't there.*hf download NousResearch/hermes-function-calling-v1"):
        mix.sample(config, tiny_tokenizer, None)


# --------------------------------------------------------------------- the commands
def test_the_command_mixes_the_sample_into_training_only_and_reports_it(tmp_path, monkeypatch, capsys, tiny_tokenizer):
    hermes_dir(tmp_path, func_calling=[ROW_A, ROW_B], glaive=[ROW_F])
    when2call_dir(tmp_path)
    make_config(tmp_path, external=external(tmp_path, hermes={"func_calling": 2, "glaive": 1}, when2call={"tool_call": 1}))
    fake = FakeGroq(scenarios())
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml")]) == 0

    train = sft_data.read_conversations(tmp_path / "sft_v1_train.jsonl")
    val = sft_data.read_conversations(tmp_path / "sft_v1_val.jsonl")
    mixed = [r for r in train if r["meta"]["kind"] in ("hermes", "when2call")]
    assert len(mixed) == 4 and len(train) + len(val) == 18 + 4
    assert not [r for r in val if r["meta"]["kind"] in ("hermes", "when2call")]
    assert all(r["meta"]["chunk_id"] for r in train + val if r["meta"]["kind"] not in ("hermes", "when2call"))
    with open(tmp_path / "work" / "review_v1.csv", encoding="utf-8", newline="") as handle:
        assert all(row["id"].startswith("v1-") for row in csv.DictReader(handle))
    report = json.loads((tmp_path / "work" / "report_v1.json").read_text(encoding="utf-8"))
    assert report["external"]["kept"] == 4 and report["train"] == len(train) and report["kept"] == 18
    out = capsys.readouterr().out
    assert "Mixing in 4 external tool-calling conversations" in out
    assert "external: hermes 3 (func_calling 2, glaive 1), when2call 1 (tool_call 1)" in out


def test_a_missing_external_folder_stops_the_run_before_the_teacher_is_asked(tmp_path, monkeypatch, capsys, tiny_tokenizer):
    make_config(tmp_path, external={"hermes": {"dir": (tmp_path / "nowhere").as_posix(), "counts": {"glaive": 1}}})
    fake = FakeGroq(scenarios())
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml")]) == 2
    assert "isn't there" in capsys.readouterr().err and fake.requests == []


def test_the_dry_run_prints_the_counts_and_writes_the_sample(tmp_path, monkeypatch, capsys, tiny_tokenizer):
    hermes_dir(tmp_path, func_calling=[ROW_A, ROW_C], glaive=[ROW_F])
    when2call_dir(tmp_path)
    make_config(tmp_path, external=external(tmp_path, hermes={"func_calling": 1, "glaive": 1}, when2call={"cannot_answer": 1}))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert mix.main(["--config", str(tmp_path / "sft_data.yaml")]) == 0
    written = sft_data.read_conversations(tmp_path / "work" / "external_v1.jsonl")
    assert sorted(r["meta"]["kind"] for r in written) == ["hermes", "hermes", "when2call"]
    out = capsys.readouterr().out
    assert "3 external tool-calling conversations kept, 3 training examples" in out
    assert "func-calling.json 2 rows, 1 usable (a tool call isn't JSON 1)" in out
    assert "func_calling: 1 of 1 asked" in out and "turns: call 1" in out
    assert "external_v1.jsonl" in out


# --------------------------------------------------------------------- the trainer's view
def test_converted_records_render_one_example_per_reply_with_the_tools_in_the_prompt(tiny_tokenizer):
    record, _ = mix.convert_hermes(ROW_A, "func_calling")
    examples, dropped = sft_data.build_examples(tiny_tokenizer, [record], max_length=100_000)
    assert len(examples) == 2 and dropped == 0
    [(prompt_text, target), (_, answer)] = sft_data.render_turns(tiny_tokenizer, record)
    assert "<tools>" in prompt_text and '"name": "get_weather"' in prompt_text and prompt_text.endswith(sft_data.THINKING_OFF)
    assert target.startswith('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>')
    assert answer.startswith("It is 4 C in Oslo")
