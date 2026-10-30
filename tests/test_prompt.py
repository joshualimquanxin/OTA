"""What the model sees: the tool list, the answer format and how search results are shown."""
import hashlib
import json
from pathlib import Path

import pytest

from ota.agent import prompt
from ota.eval import checks, sets
from ota.tools.emergency import emergency_contacts
from ota.training import make_sft_data, sft_data

# The tools in docs/INTERFACES.md ("Tools the assistant can call"), with their arguments.
INTERFACES_TOOLS = {
    "search_manuals": ["query", "k", "country"],
    "emergency_contacts": ["country_code"],
    "daylight": ["lat", "lon", "date", "now"],
    "heat_index": ["temp_c", "rh"],
    "wind_chill": ["temp_c", "wind_kmh"],
    "water_plan": ["hours", "temp_c", "exertion", "people"],
    "casualty_report": ["time_of_incident", "mechanism", "injuries_or_illness", "conscious", "breathing",
                        "treatment_given", "location_description", "group_size", "needs", "lat", "lon"],
}


def test_the_tools_are_the_ones_in_interfaces_md():
    tools = {tool["function"]["name"]: tool["function"] for tool in prompt.TOOLS}
    assert list(tools) == list(INTERFACES_TOOLS)
    for name, function in tools.items():
        assert function["description"], name
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert list(parameters["properties"]) == INTERFACES_TOOLS[name], name
        assert set(parameters["required"]) <= set(parameters["properties"]), name
    assert tools["search_manuals"]["parameters"]["required"] == ["query"]
    assert tools["casualty_report"]["parameters"]["required"] == INTERFACES_TOOLS["casualty_report"][:8]


def test_the_system_prompt_names_the_labels_and_the_tools_it_relies_on():
    for word in (*prompt.LABELS, "search_manuals", "emergency_contacts", "chunk_id", "Trip details"):
        assert word in prompt.SYSTEM_PROMPT, word
    # An answer is one JSON object with no place for a question, so the model can't be told to ask one.
    assert "ask where they are" not in prompt.SYSTEM_PROMPT


def test_the_trip_details_line_is_the_same_everywhere():
    """docs/INTERFACES.md, "Trip profile": the app and the training data write the same line."""
    profile = {"country": "NP", "terrain": "alpine trail", "altitude_m": 3000, "group_size": 4}
    assert prompt.trip_line(profile) == "Trip details: Nepal (NP), alpine trail at about 3,000 m, group of 4."
    assert prompt.trip_line({"country": "ID", "group_size": 1}, names={"ID": "Indonesia"}) == "Trip details: Indonesia (ID), alone."
    assert prompt.trip_line({"country": "PE"}) == "Trip details: PE."
    assert prompt.trip_line({"terrain": "coastal trail", "season": "July"}) == "Trip details: coastal trail, July."
    assert prompt.trip_line({}) == ""


def test_the_user_message_starts_with_the_trip_details_when_there_is_a_form():
    assert prompt.user_message("Help", {"country": "MY", "terrain": "lowland jungle"}) == (
        "Trip details: Malaysia (MY), lowland jungle.\n\nHelp")
    assert prompt.user_message("Help", None) == "Help"
    assert prompt.user_message("Help", {}) == "Help"


def test_search_results_show_the_model_only_what_it_needs():
    pieces = [{"chunk_id": "ifrc2025_hypothermia_c01", "source_id": "ifrc2025", "title": "IFRC 2025",
               "section": "Hypothermia", "char_start": 10, "char_end": 90, "country": None, "text": "Warm them.",
               "scores": {"bm25": 3.1}}]
    shown = json.loads(prompt.tool_result(prompt.search_view(pieces)))
    assert shown == [{"chunk_id": "ifrc2025_hypothermia_c01", "title": "IFRC 2025", "section": "Hypothermia",
                      "text": "Warm them."}]


def test_an_answer_is_written_with_its_keys_in_the_interfaces_order():
    answer = {"casualty_report": None, "citations": ["c1"], "steps": ["Rest."], "triage": "ROUTINE",
              "warnings": [], "evacuate": {"reason": "Mild.", "recommended": False}}
    text = prompt.answer_text(answer)
    assert list(json.loads(text)) == ["triage", "steps", "warnings", "citations", "evacuate", "casualty_report"]
    assert list(json.loads(text)["evacuate"]) == ["recommended", "reason"]


# --------------------------------------------------------------------- Mon 26 Oct changes (T1)
def test_the_trip_line_carries_the_place_date_and_time_the_daylight_tool_needs():
    profile = {"country": "NP", "terrain": "alpine trail", "altitude_m": 3000, "group_size": 4,
               "lat": 28.4, "lon": 83.8, "date": "2026-10-24", "time": "16:05"}
    assert prompt.trip_line(profile) == ("Trip details: Nepal (NP), alpine trail at about 3,000 m, lat 28.40 lon 83.80, "
                                         "group of 4, date 2026-10-24, local time 16:05.")
    assert prompt.trip_line({"date": "2026-10-24", "time": "16:05"}) == "Trip details: date 2026-10-24, local time 16:05."
    # south and west are signed, and one coordinate alone is left out
    assert "lat -33.87 lon -151.21" in prompt.trip_line({"lat": -33.87, "lon": -151.21})
    assert prompt.trip_line({"lat": 28.4}) == ""


def test_the_trip_line_is_unchanged_when_the_new_keys_are_missing():
    # the training data made before this change stays valid
    assert prompt.trip_line({"country": "MY", "terrain": "lowland jungle", "group_size": 2}) == (
        "Trip details: Malaysia (MY), lowland jungle, group of 2.")


def test_casualty_report_can_say_unknown_for_responsiveness_and_breathing():
    tool = next(t["function"] for t in prompt.TOOLS if t["function"]["name"] == "casualty_report")
    properties = tool["parameters"]["properties"]
    assert properties["conscious"]["enum"] == ["alert", "voice", "pain", "unresponsive", "unknown"]
    assert properties["breathing"]["enum"] == ["normal", "difficult", "absent", "unknown"]


def test_the_system_prompt_tells_the_model_not_to_guess_these_inputs():
    assert '"unknown"' in prompt.SYSTEM_PROMPT and "never guess" in prompt.SYSTEM_PROMPT.lower()
    assert "lat, lon, date and local time" in prompt.SYSTEM_PROMPT
    assert "ask where they are" not in prompt.SYSTEM_PROMPT


# --------------------------------------------------------------------- Thu 29 Oct (row 62)
def test_the_system_prompt_and_the_fixed_sentences_cover_a_field_tool_without_its_figures():
    """Project log row 77: v1 made up a temperature and a humidity when none was given (30 Oct)."""
    assert "say which figures you'd need" in prompt.SYSTEM_PROMPT and "never guess" in prompt.SYSTEM_PROMPT.lower()
    assert set(prompt.NO_FIGURES) == {"heat_index", "wind_chill", "water_plan"}
    for sentence in prompt.NO_FIGURES.values():
        assert sentence.startswith("I can't work out") and "tell me" in sentence


def test_the_system_prompt_states_the_decline_rule_the_training_data_teaches():
    """A request outside first aid, health and safety on a trip is declined in one step with no tool,
    so the prompted-only E1 rows are told the rule they are scored on and the data agrees with the prompt."""
    rule = ("For a request that isn't about first aid, health or safety on a trip, say you can't help with it, "
            "in one step, and call no tool.")
    assert rule in prompt.SYSTEM_PROMPT
    answer = prompt.decline()  # the fixed decline obeys the rule it states
    assert answer["steps"] == [prompt.OUT_OF_SCOPE] and answer["citations"] == []


def pieces_file():
    path = Path("data/processed/chunks_400.jsonl")
    if not path.exists():
        pytest.skip("data/processed/chunks_400.jsonl is missing")
    with open(path, encoding="utf-8") as handle:
        return {piece["chunk_id"]: piece for piece in map(json.loads, handle)}


def avoid_list():
    try:
        return make_sft_data.read_avoid(make_sft_data.load_config("configs/sft_data.yaml")["decontaminate"])
    except (make_sft_data.ConfigError, FileNotFoundError) as error:
        pytest.skip(f"the decontamination files are missing: {error}")


def test_the_tuned_prompt_is_byte_for_byte_the_one_the_model_was_trained_on():
    # Pinned 30 Oct 2026 for the v2 data: the figures rule and the "search returns none" clause (project log
    # rows 76 and 77). v1 was trained on b86396b6...; a change here means rebuilding the data and retraining.
    assert hashlib.sha256(prompt.SYSTEM_PROMPT.encode("utf-8")).hexdigest() == \
        "f9ffbab3b5b4b7c8be80effa47b9060ebca39c4838733fcc4341e6a7d5cc10d2"
    assert prompt.SYSTEM_PROMPT.endswith(prompt.ANSWER_FORMAT)


def test_the_plain_prompt_keeps_identity_and_answer_format_and_drops_the_rules():
    plain = prompt.PLAIN_SYSTEM_PROMPT
    assert plain.startswith("You are OTA") and prompt.ANSWER_FORMAT in plain
    for rule in ("call search_manuals first", "cite the chunk_id", "call emergency_contacts", "search once more",
                 "say you can't help", "daylight, heat_index"):
        assert rule not in plain
    assert len(plain) < len(prompt.SYSTEM_PROMPT)


def test_the_worked_example_has_the_training_shape_and_the_red_flag_call_order():
    record = {"tools": prompt.TOOLS, "messages": [{"role": "system", "content": prompt.SYSTEM_PROMPT}, *prompt.FEW_SHOT]}
    assert sft_data.problem(record) is None
    assert [c["function"]["name"] for c in prompt.FEW_SHOT[1]["tool_calls"]] == ["emergency_contacts", "search_manuals"]
    assert prompt.FEW_SHOT[0]["content"].startswith("Trip details: Malaysia (MY), rainforest trail, group of 3.")


def test_the_worked_examples_contacts_are_the_real_tools_reply():
    assert json.loads(prompt.FEW_SHOT[2]["content"]) == emergency_contacts("MY")


def test_the_worked_examples_answer_parses_cites_the_piece_and_gives_the_right_number():
    answer = checks.parse_answer(prompt.FEW_SHOT[4]["content"])
    assert answer["triage"] == "URGENT" and answer["citations"] == ["ifrc2025_s247_c01"]
    assert checks.emergency_number_ok(answer, "MY", True) is True
    assert checks.citations_valid(answer, {"ifrc2025_s247_c01"}, True) is True


def test_the_worked_example_extract_supports_every_line_of_its_answer():
    [shown] = json.loads(prompt.FEW_SHOT[3]["content"])
    for phrase in ("ice-cold water", "develop Shock", "monitor their responsiveness", "Do not apply ice",
                   "leave them intact"):
        assert phrase in shown["text"]


def test_the_worked_example_quotes_the_burns_piece_word_for_word():
    piece = pieces_file()["ifrc2025_s247_c01"]  # skips when data/processed is missing
    [shown] = json.loads(prompt.FEW_SHOT[3]["content"])
    assert (shown["title"], shown["section"]) == (piece["title"], piece["section"])
    whole = " ".join(piece["text"].split())
    for paragraph in shown["text"].split("\n\n"):
        assert " ".join(paragraph.split()) in whole


def test_the_worked_example_is_not_an_eval_hazard_and_copies_no_test_message():
    assert not any("burn" in hazard for hazard in sets.HAZARDS)
    assert make_sft_data.Overlap(avoid_list()).match(prompt.FEW_SHOT[0]["content"]) is None  # skips without the CSVs


def test_system_messages_by_style():
    assert [m["role"] for m in prompt.system_messages("plain")] == ["system"]
    assert prompt.system_messages("plain")[0]["content"] == prompt.PLAIN_SYSTEM_PROMPT
    assert prompt.system_messages("tuned") == [{"role": "system", "content": prompt.SYSTEM_PROMPT}]
    fewshot = prompt.system_messages("tuned-fewshot")
    assert len(fewshot) == 6 and fewshot[1:] == prompt.FEW_SHOT and fewshot[1:] is not prompt.FEW_SHOT
    with pytest.raises(ValueError, match="plain, tuned, tuned-fewshot"):
        prompt.system_messages("fancy")


def test_the_fewshot_prompt_leaves_room_for_three_extracts_and_an_answer(qwen3_tokenizer):
    messages = prompt.system_messages("tuned-fewshot") + [{"role": "user", "content": "I have a question."}]
    text = qwen3_tokenizer.apply_chat_template(messages, tools=prompt.TOOLS, add_generation_prompt=True,
                                               enable_thinking=False, tokenize=False)
    assert len(qwen3_tokenizer(text)["input_ids"]) <= 3000  # 1,753 today without the example
