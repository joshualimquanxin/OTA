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
