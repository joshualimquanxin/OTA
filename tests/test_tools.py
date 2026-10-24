"""The field tools (team plan T1, T2; the tool table in docs/INTERFACES.md)."""
import inspect
import json
import re

import pytest

from ota import tools
from ota.agent import prompt
from ota.tools import casualty, daylight, manuals, water, weather

SCHEMAS = {tool["function"]["name"]: tool["function"] for tool in prompt.TOOLS}


# --------------------------------------------------------------------- the tools match the table the model is trained on
@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_every_tool_the_model_knows_has_a_function_with_the_same_arguments(name):
    function = tools.FUNCTIONS[name]
    parameters = inspect.signature(function).parameters
    assert set(parameters) == set(SCHEMAS[name]["parameters"]["properties"])
    required = {p for p, spec in parameters.items() if spec.default is inspect.Parameter.empty}
    assert required == set(SCHEMAS[name]["parameters"]["required"])
    # The first line of the docstring is the description the model reads (and what MCP would show).
    assert function.__doc__.strip().splitlines()[0] == SCHEMAS[name]["description"]


def test_no_extra_tools_hide_in_the_registry():
    assert set(tools.FUNCTIONS) == set(SCHEMAS)


# --------------------------------------------------------------------- run_tool: what the assistant calls
def test_emergency_contacts_for_a_known_country():
    result = tools.run_tool("emergency_contacts", {"country_code": "NP"})
    assert result["country_code"] == "NP" and result["country"] == "Nepal"
    assert {"service": "ambulance", "number": "102"} in result["numbers"]
    assert result["source"].startswith("http")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", result["checked"])


def test_emergency_contacts_for_an_unknown_country_is_the_error_in_the_table():
    assert tools.run_tool("emergency_contacts", {"country_code": "PE"}) == {
        "error": "No emergency numbers for PE. Known countries: MY, NP, JP."}


def test_an_unknown_tool_is_an_error_that_lists_the_tools():
    result = tools.run_tool("nope", {})
    assert "nope" in result["error"] and "emergency_contacts" in result["error"]


def test_a_missing_argument_is_named():
    result = tools.run_tool("heat_index", {"temp_c": 33})
    assert "rh" in result["error"]


def test_a_wrongly_typed_argument_is_named_with_what_would_work():
    result = tools.run_tool("heat_index", {"temp_c": "hot", "rh": 80})
    assert "temp_c" in result["error"] and "number" in result["error"]


def test_an_argument_outside_its_choices_lists_them():
    result = tools.run_tool("water_plan", {"hours": 6, "temp_c": 30, "exertion": "insane", "people": 4})
    assert "exertion" in result["error"] and "low, moderate, high" in result["error"]


def test_an_argument_the_tool_does_not_take_is_named():
    result = tools.run_tool("emergency_contacts", {"country_code": "NP", "extra": 1})
    assert "extra" in result["error"]


def test_arguments_must_be_an_object():
    assert "error" in tools.run_tool("emergency_contacts", "NP")


def test_a_tool_that_crashes_returns_an_error_instead_of_a_stack_trace():
    def boom(country_code):
        raise RuntimeError("the table is gone")

    result = tools.run_tool("emergency_contacts", {"country_code": "NP"}, functions={"emergency_contacts": boom})
    assert result == {"error": "emergency_contacts failed: RuntimeError: the table is gone"}


def test_a_tool_that_is_not_built_yet_says_so():
    def later(temp_c, rh):
        raise NotImplementedError

    result = tools.run_tool("heat_index", {"temp_c": 33, "rh": 80}, functions={"heat_index": later})
    assert result == {"error": "heat_index isn't built yet (team plan T2)."}


def test_a_tool_must_return_json_the_model_can_read():
    result = tools.run_tool("emergency_contacts", {"country_code": "NP"}, functions={"emergency_contacts": lambda country_code: "999"})
    assert "error" in result


# --------------------------------------------------------------------- search_manuals wraps the search
def test_search_manuals_shows_the_pieces_without_scores_and_offsets(monkeypatch):
    calls = []

    def fake_search(query, k, country):
        calls.append((query, k, country))
        return [{"chunk_id": "c1", "source_id": "s", "title": "T", "section": "S: sub", "char_start": 0, "char_end": 5,
                 "country": None, "text": "hello", "scores": {"dense": 0.9}}]

    monkeypatch.setattr("ota.retrieval.search.search", fake_search)
    view = tools.run_tool("search_manuals", {"query": "snake bite", "k": 2, "country": "MY"})
    assert view == [{"chunk_id": "c1", "title": "T", "section": "S: sub", "text": "hello"}]  # a list, as in the training data
    assert calls == [("snake bite", 2, "MY")]


def test_search_manuals_searches_three_pieces_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr("ota.retrieval.search.search", lambda query, k, country: calls.append((k, country)) or [])
    assert manuals.search_manuals("snake bite") == []
    assert calls == [(3, None)]


# --------------------------------------------------------------------- the command line
def test_command_line_arguments_are_json_when_they_can_be():
    assert tools.parse_arguments(["temp_c=33", "rh=80.5", "treatment_given=[\"splint\"]", "mechanism=a fall", "ok=true"]) == {
        "temp_c": 33, "rh": 80.5, "treatment_given": ["splint"], "mechanism": "a fall", "ok": True}


def test_the_command_prints_the_tool_result(capsys):
    assert tools.main(["emergency_contacts", "country_code=JP"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["country"] == "Japan"


# --------------------------------------------------------------------- T2 (Nixon): the five tools to write
# Reference values from the published formulas and tables, not from our code. The tests call the
# functions directly (run_tool would turn the stub's NotImplementedError into an error message).
# Each test fails until its tool is written. When one passes, delete its xfail line.
T2 = dict(strict=True, raises=NotImplementedError)


@pytest.mark.xfail(reason="T2 (Nixon): heat_index", **T2)
def test_heat_index_hot_and_humid_is_danger():
    # 33 °C = 91.4 °F at 80% humidity: the NWS equation gives 118.7 °F = 48.1 °C, in the "danger" band.
    result = weather.heat_index(33, 80)
    assert result["risk"] == "danger" and abs(result["heat_index_c"] - 48.1) <= 0.5
    assert result["source"] == "US NWS"


@pytest.mark.xfail(reason="T2 (Nixon): heat_index", **T2)
@pytest.mark.parametrize("temp_c, rh, risk", [(30, 50, "caution"), (33, 50, "extreme caution"),
                                              (35, 60, "danger"), (40, 70, "extreme danger")])
def test_heat_index_risk_bands_follow_the_nws_chart(temp_c, rh, risk):
    assert weather.heat_index(temp_c, rh)["risk"] == risk


@pytest.mark.xfail(reason="T2 (Nixon): wind_chill", **T2)
def test_wind_chill_cold_and_windy():
    # -5 °C with a 30 km/h wind: the NWS equation gives 8.6 °F = -13.0 °C.
    result = weather.wind_chill(-5, 30)
    assert abs(result["wind_chill_c"] - (-13.0)) <= 0.3 and result["source"] == "US NWS"


@pytest.mark.xfail(reason="T2 (Nixon): wind_chill", **T2)
@pytest.mark.parametrize("temp_c, wind_kmh", [(15, 30), (-5, 3)], ids=["too warm", "too calm"])
def test_wind_chill_outside_the_formula_is_an_error(temp_c, wind_kmh):
    assert "error" in weather.wind_chill(temp_c, wind_kmh)


@pytest.mark.xfail(reason="T2 (Nixon): daylight", **T2)
def test_daylight_left_in_kathmandu():
    # Kathmandu, 24 Oct 2026: sunset 17:26 local time (sunrise-sunset.org gives 11:41:43 UTC; Nepal is UTC+5:45).
    result = daylight.daylight(27.7172, 85.3240, "2026-10-24", "16:05")
    assert result["sunset"] in ("17:25", "17:26", "17:27")
    assert abs(result["daylight_left_h"] - 1.35) <= 0.1


@pytest.mark.xfail(reason="T2 (Nixon): daylight", **T2)
def test_after_sunset_there_is_no_daylight_left():
    result = daylight.daylight(27.7172, 85.3240, "2026-10-24", "18:30")
    assert result["daylight_left_h"] == 0


@pytest.mark.xfail(reason="T2 (Nixon): water_plan", **T2)
def test_water_plan_adds_up_and_cites_its_guideline():
    result = water.water_plan(6, 30, "moderate", 4)
    assert result["litres_total"] == pytest.approx(result["litres_per_person"] * 4)
    assert result["litres_per_person"] >= 2 and result["source"]
    longer = water.water_plan(8, 30, "moderate", 4)
    assert longer["litres_per_person"] >= result["litres_per_person"]


@pytest.mark.xfail(reason="T2 (Nixon): casualty_report", **T2)
def test_casualty_report_fills_the_handover_form_and_a_short_text():
    result = casualty.casualty_report(
        time_of_incident="14:05", mechanism="fall of about 3 m onto rocks", injuries_or_illness="suspected broken lower leg",
        conscious="voice", breathing="normal", treatment_given=["splinted the leg", "kept warm"],
        location_description="Annapurna trail, 2 h above Ghorepani", group_size=4, needs="stretcher")
    report = result["report"]
    assert set(report) == {"time_of_incident", "mechanism", "injuries_or_illness", "signs", "treatment_given", "location", "group_size", "needs"}
    assert report["signs"] == {"conscious": "voice", "breathing": "normal", "notes": ""} or report["signs"]["conscious"] == "voice"
    assert report["location"] == {"description": "Annapurna trail, 2 h above Ghorepani", "lat": None, "lon": None}
    assert len(result["text"]) <= 160 and "14:05" in result["text"] and "fall" in result["text"]
