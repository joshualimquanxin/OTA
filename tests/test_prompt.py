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
    for word in (*prompt.LABELS, "search_manuals", "emergency_contacts", "chunk_id"):
        assert word in prompt.SYSTEM_PROMPT, word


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
