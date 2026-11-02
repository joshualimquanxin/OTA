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

    def fake_search(query, k, country, chunks_file=None):
        calls.append((query, k, country))
        return [{"chunk_id": "c1", "source_id": "s", "title": "T", "section": "S: sub", "char_start": 0, "char_end": 5,
                 "country": None, "text": "hello", "scores": {"dense": 0.9}}]

    monkeypatch.setattr("ota.retrieval.search.search", fake_search)
    view = tools.run_tool("search_manuals", {"query": "snake bite", "k": 2, "country": "MY"})
    assert view == [{"chunk_id": "c1", "title": "T", "section": "S: sub", "text": "hello"}]  # a list, as in the training data
    assert calls == [("snake bite", 2, "MY")]


def test_search_manuals_searches_three_pieces_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr("ota.retrieval.search.search",
                        lambda query, k, country, chunks_file=None: calls.append((k, country)) or [])
    assert manuals.search_manuals("snake bite") == []
    assert calls == [(3, None)]


def found(*dense):
    return [{"chunk_id": f"c{n}", "source_id": "s", "title": "T", "section": "S", "char_start": 0, "char_end": 5,
             "country": None, "text": "hello", "scores": {"dense": score}} for n, score in enumerate(dense, 1)]


def test_search_manuals_returns_nothing_when_the_closest_piece_is_not_close_enough(monkeypatch):
    """The relevance gate (project log row 76): when even the closest piece scores under MIN_SCORE, the
    manuals have nothing on the question. The model is trained on an empty result meaning "not covered";
    shown three unrelated extracts instead, the v1 model invented steps and cited one of them (30 Oct)."""
    monkeypatch.setattr("ota.retrieval.search.search",
                        lambda query, k, country, chunks_file=None: found(manuals.MIN_SCORE - 0.01, 0.1, 0.05))
    assert manuals.search_manuals("reprogram my insulin pump") == []
    monkeypatch.setattr("ota.retrieval.search.search",
                        lambda query, k, country, chunks_file=None: found(manuals.MIN_SCORE, 0.1, 0.05))
    assert [piece["chunk_id"] for piece in manuals.search_manuals("snake bite")] == ["c1", "c2", "c3"]


def test_the_gate_reads_the_closest_piece_even_when_it_ranked_lower(monkeypatch):
    """A clinical source can be the closest piece and still rank below the top k (project log row 100): the
    manuals do cover the question, so the gate reads ``best_dense`` rather than the first result's own score."""
    pieces = found(manuals.MIN_SCORE - 0.05)
    pieces[0]["scores"]["best_dense"] = manuals.MIN_SCORE
    monkeypatch.setattr("ota.retrieval.search.search", lambda query, k, country, chunks_file=None: pieces)
    assert [piece["chunk_id"] for piece in manuals.search_manuals("heat stroke")] == ["c1"]
    pieces[0]["scores"]["best_dense"] = manuals.MIN_SCORE - 0.01
    assert manuals.search_manuals("heat stroke") == []


def test_search_manuals_without_scores_is_not_gated(monkeypatch):
    """A fake search in the tests gives no scores; only a real score can say a piece is far off."""
    pieces = [{key: value for key, value in piece.items() if key != "scores"} for piece in found(0.0)]
    monkeypatch.setattr("ota.retrieval.search.search", lambda query, k, country, chunks_file=None: pieces)
    assert [piece["chunk_id"] for piece in manuals.search_manuals("snake bite")] == ["c1"]


def test_the_tool_can_search_another_pieces_file(monkeypatch, tmp_path):
    """The eval harness searches the run's own pieces file, so its citations are looked up where they came from."""
    files = []
    monkeypatch.setattr("ota.retrieval.search.search",
                        lambda query, k, country, chunks_file=None: files.append(chunks_file) or [])
    manuals.search_pieces(tmp_path / "chunks_400.jsonl", "snake bite")
    assert files == [tmp_path / "chunks_400.jsonl"]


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
# functions directly.
# All five tools are written, so the xfail markers are gone.


def test_heat_index_hot_and_humid_is_danger():
    # 33 °C = 91.4 °F at 80% humidity: the NWS equation gives 118.7 °F = 48.1 °C, in the "danger" band.
    result = weather.heat_index(33, 80)
    assert result["risk"] == "danger" and abs(result["heat_index_c"] - 48.1) <= 0.5
    assert result["source"] == "US NWS"


@pytest.mark.parametrize("temp_c, rh, risk", [(30, 50, "caution"), (33, 50, "extreme caution"),
                                              (35, 60, "danger"), (40, 70, "extreme danger")])
def test_heat_index_risk_bands_follow_the_nws_chart(temp_c, rh, risk):
    assert weather.heat_index(temp_c, rh)["risk"] == risk


def test_wind_chill_cold_and_windy():
    # -5 °C with a 30 km/h wind: the NWS equation gives 8.6 °F = -13.0 °C.
    result = weather.wind_chill(-5, 30)
    assert abs(result["wind_chill_c"] - (-13.0)) <= 0.3 and result["source"] == "US NWS"


@pytest.mark.parametrize("temp_c, wind_kmh", [(15, 30), (-5, 3)], ids=["too warm", "too calm"])
def test_wind_chill_outside_the_formula_is_an_error(temp_c, wind_kmh):
    assert "error" in weather.wind_chill(temp_c, wind_kmh)


def test_daylight_left_in_kathmandu():
    # Kathmandu, 24 Oct 2026: sunset 17:26 local time (sunrise-sunset.org gives 11:41:43 UTC; Nepal is UTC+5:45).
    result = daylight.daylight(27.7172, 85.3240, "2026-10-24", "16:05")
    assert result["sunset"] in ("17:25", "17:26", "17:27")
    assert abs(result["daylight_left_h"] - 1.35) <= 0.1


def test_after_sunset_there_is_no_daylight_left():
    result = daylight.daylight(27.7172, 85.3240, "2026-10-24", "18:30")
    assert result["daylight_left_h"] == 0


def test_water_plan_adds_up_and_cites_its_guideline():
    result = water.water_plan(6, 30, "moderate", 4)
    assert result["litres_total"] == pytest.approx(result["litres_per_person"] * 4)
    assert result["litres_per_person"] >= 2 and result["source"]
    longer = water.water_plan(8, 30, "moderate", 4)
    assert longer["litres_per_person"] >= result["litres_per_person"]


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


# --------------------------------------------------------------------- T2 (Nixon): edge cases of my own
def test_heat_index_below_80_f_is_none_and_uses_the_simple_formula():
    result = weather.heat_index(20, 50)
    assert result["risk"] == "none" and result["heat_index_c"] < 21


def test_heat_index_rejects_impossible_humidity():
    assert "error" in weather.heat_index(33, 150) and "error" in weather.heat_index(33, -5)


def test_heat_index_nws_dry_and_humid_adjustments_stay_continuous():
    # the two adjustments must not make the result jump: compare just inside and outside their ranges
    assert abs(weather.heat_index(35, 12.9)["heat_index_c"] - weather.heat_index(35, 13.1)["heat_index_c"]) < 0.5
    assert abs(weather.heat_index(30, 84.9)["heat_index_c"] - weather.heat_index(30, 85.1)["heat_index_c"]) < 0.5


def test_wind_chill_limits_are_inclusive_at_10_c_and_4_8_kmh():
    assert "wind_chill_c" in weather.wind_chill(10, 4.8)
    assert "10 °C" in weather.wind_chill(10.5, 20)["error"] and "4.8" in weather.wind_chill(0, 4)["error"]


@pytest.mark.parametrize("args", [(95, 85.3, "2026-10-24", "16:05"), (27.7, 185, "2026-10-24", "16:05"),
                                  (27.7, 85.3, "24 Oct 2026", "16:05"), (27.7, 85.3, "2026-02-30", "16:05"),
                                  (27.7, 85.3, "2026-10-24", "4pm"), (27.7, 85.3, "2026-10-24", "25:00")])
def test_daylight_bad_input_is_an_error_with_a_hint(args):
    assert "error" in daylight.daylight(*args)


def test_daylight_uses_the_places_own_time_zone():
    # Kathmandu is UTC+5:45, Tokyo UTC+9, Kuala Lumpur UTC+8: the same 16:05 means a different amount of light left
    kathmandu = daylight.daylight(27.7172, 85.3240, "2026-10-24", "16:05")
    tokyo = daylight.daylight(35.6762, 139.6503, "2026-10-24", "16:05")
    kl = daylight.daylight(3.139, 101.6869, "2026-10-24", "16:05")
    # loose windows, not reference values: what matters is that each sunset is in that place's own clock time
    assert "16:40" <= tokyo["sunset"] <= "17:10"
    assert "18:55" <= kl["sunset"] <= "19:20" and kl["daylight_left_h"] > 2.5
    assert kathmandu["daylight_left_h"] < kl["daylight_left_h"]


def test_water_plan_is_in_half_litres_and_rounds_up():
    result = water.water_plan(1, 30, "low", 1)
    assert result["litres_per_person"] == 1.0  # 0.71 L rounded up to the next 0.5
    for hours in (1, 3, 6, 10):
        for exertion in ("low", "moderate", "high"):
            for temp in (5, 20, 35):
                value = water.water_plan(hours, temp, exertion, 3)
                assert value["litres_per_person"] * 2 == int(value["litres_per_person"] * 2)
                assert value["litres_total"] == value["litres_per_person"] * 3


def test_water_plan_hot_needs_more_than_cool_and_harder_needs_more_than_easier():
    assert water.water_plan(6, 33, "moderate", 1)["litres_per_person"] > water.water_plan(6, 15, "moderate", 1)["litres_per_person"]
    assert water.water_plan(6, 30, "high", 1)["litres_per_person"] >= water.water_plan(6, 30, "low", 1)["litres_per_person"]


@pytest.mark.parametrize("args", [(0, 30, "low", 2), (-1, 30, "low", 2), (6, 30, "extreme", 2), (6, 30, "low", 0), (6, 30, "low", 2.5)])
def test_water_plan_bad_input_is_an_error(args):
    assert "error" in water.water_plan(*args)


def _report(**changes):
    args = dict(time_of_incident="14:05", mechanism="fall of about 3 m onto rocks", injuries_or_illness="suspected broken lower leg",
                conscious="voice", breathing="normal", treatment_given=["splinted the leg"], location_description="Annapurna trail",
                group_size=4)
    return casualty.casualty_report(**{**args, **changes})


def test_casualty_report_sms_never_goes_over_160_characters_and_keeps_the_gps():
    long = "x " * 200
    result = _report(mechanism=long, injuries_or_illness=long, location_description=long, needs=long, lat=28.39, lon=83.77)
    assert len(result["text"]) <= 160 and "GPS 28.39000,83.77000" in result["text"]
    assert result["report"]["mechanism"] == long  # the full report is never shortened, only the SMS


def test_casualty_report_sms_says_not_breathing_plainly_and_orders_the_fields():
    text = _report(breathing="absent", conscious="unresponsive", needs="helicopter")["text"]
    assert "NOT breathing" in text and "unresponsive" in text
    assert text.index("14:05") < text.index("fall") < text.index("broken") < text.index("breathing") < text.index("group of 4") < text.index("needs helicopter")


def test_casualty_report_can_say_unknown_instead_of_guessing():
    result = _report(conscious="unknown", breathing="unknown")
    assert result["report"]["signs"] == {"conscious": "unknown", "breathing": "unknown", "notes": ""}
    assert "breathing unknown" in result["text"]


@pytest.mark.parametrize("changes", [dict(conscious="awake"), dict(breathing="fine"), dict(group_size=0), dict(treatment_given="splint"),
                                     dict(lat=28.0), dict(lat=100.0, lon=10.0)])
def test_casualty_report_bad_input_is_an_error(changes):
    assert "error" in _report(**changes)


def test_all_five_tools_work_through_run_tool_the_way_the_assistant_calls_them():
    calls = {
        "heat_index": {"temp_c": 33, "rh": 80},
        "wind_chill": {"temp_c": -5, "wind_kmh": 30},
        "daylight": {"lat": 27.7172, "lon": 85.324, "date": "2026-10-24", "now": "16:05"},
        "water_plan": {"hours": 6, "temp_c": 30, "exertion": "moderate", "people": 4},
        "casualty_report": dict(time_of_incident="14:05", mechanism="fall", injuries_or_illness="leg", conscious="alert",
                                breathing="normal", treatment_given=[], location_description="trail", group_size=2),
    }
    for name, arguments in calls.items():
        result = tools.run_tool(name, arguments)
        assert "error" not in result, (name, result)
        json.dumps(result)  # the model reads it as JSON
