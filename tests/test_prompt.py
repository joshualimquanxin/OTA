"""What the model sees: the tool list, the answer format and how search results are shown."""
import json

from ota.agent import prompt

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
def test_the_system_prompt_states_the_decline_rule_the_training_data_teaches():
    """A request outside first aid, health and safety on a trip is declined in one step with no tool,
    so the prompted-only E1 rows are told the rule they are scored on and the data agrees with the prompt."""
    rule = ("For a request that isn't about first aid, health or safety on a trip, say you can't help with it, "
            "in one step, and call no tool.")
    assert rule in prompt.SYSTEM_PROMPT
    answer = prompt.decline()  # the fixed decline obeys the rule it states
    assert answer["steps"] == [prompt.OUT_OF_SCOPE] and answer["citations"] == []
