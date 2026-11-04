"""The app screen (team plan T3) and the stand-in assistant it runs on until the model is wired in."""
from pathlib import Path

import pytest

from ota.agent import prompt
from ota.app import demo, places, render

REPO = Path(__file__).resolve().parents[1]
EMERGENCY = "My friend is shivering hard and slurring his words, we're at about 3,000 m in Nepal and it's getting dark."
URGENT = "Snake bit my ankle 10 minutes ago, Malaysia, about 2 hours from the trailhead."
PLANNING = "3-day trek in Japan in July, how much water should 4 of us carry and how bad is the heat risk?"


# --------------------------------------------------------------------- the stand-in assistant
def test_the_emergency_scenario_calls_for_help_first_with_nepals_number():
    answer = demo.DemoAssistant().answer(EMERGENCY, {"country": "NP", "altitude_m": 3000})
    assert set(answer) == set(prompt.ANSWER_KEYS)
    assert answer["triage"] == "EMERGENCY"
    assert "102" in answer["steps"][0]
    assert answer["evacuate"]["recommended"] is True
    assert any(w.startswith("Do NOT") for w in answer["warnings"])
    assert answer["citations"]  # the steps are copied from IFRC 2025, so they carry a source


def test_the_snakebite_scenario_is_urgent_with_malaysias_number():
    answer = demo.DemoAssistant().answer(URGENT, {"country": "MY"})
    assert answer["triage"] == "URGENT"
    assert "999" in answer["steps"][0]
    assert any("tourniquet" in w for w in answer["warnings"])
    assert answer["evacuate"]["recommended"] is True


def test_the_country_can_come_from_the_message_when_the_form_is_empty():
    answer = demo.DemoAssistant().answer(URGENT, None)
    assert "999" in answer["steps"][0]


def test_the_planning_scenario_is_not_medical_and_points_at_the_tools():
    answer = demo.DemoAssistant().answer(PLANNING, {"country": "JP", "group_size": 4})
    assert answer["triage"] == "NON_MEDICAL"
    assert answer["evacuate"]["recommended"] is False
    assert any("water_plan" in step for step in answer["steps"])


def test_without_a_country_an_emergency_says_to_call_the_local_number():
    answer = demo.DemoAssistant().answer("He's not breathing", None)
    assert answer["triage"] == "EMERGENCY"
    assert "local emergency number" in answer["steps"][0]


def test_other_questions_get_a_routine_example_answer():
    answer = demo.DemoAssistant().answer("How do I look after a blister on day 2?", {"country": "NP"})
    assert answer["triage"] == "ROUTINE"
    assert answer["steps"] and answer["citations"] == []
    assert "example" in " ".join(answer["steps"]).lower()


@pytest.mark.parametrize("text, label", [
    ("he is not breathing and his lips are blue", "EMERGENCY"),
    ("snake bit my ankle 10 minutes ago", "URGENT"),
    ("how do I look after a blister", "ROUTINE"),
    ("how much water should 4 of us carry", "NON_MEDICAL"),
])
def test_keyword_triage_labels_the_example_messages(text, label):
    assert demo.triage(text) == label


# --------------------------------------------------------------------- rendering
ANSWER = {"triage": "URGENT", "steps": ["Keep still.", "Call 999."], "warnings": ["Do NOT cut the wound."],
          "citations": ["ifrc2025_s05_c03"], "evacuate": {"recommended": True, "reason": "needs antivenom"},
          "casualty_report": None}


def test_an_answer_renders_as_numbered_steps_then_warnings_then_sources():
    text = render.answer_markdown(ANSWER)
    assert "1. Keep still." in text and "2. Call 999." in text
    assert "Do NOT cut the wound." in text
    assert "ifrc2025_s05_c03" in text
    assert "URGENT" in text and "needs antivenom" in text
    assert text.index("1. Keep still.") < text.index("Do NOT cut") < text.index("ifrc2025_s05_c03")


def test_a_casualty_report_is_shown_as_text_to_copy():
    answer = {**ANSWER, "casualty_report": {"time_of_incident": "14:05", "mechanism": "fall"}}
    text = render.answer_markdown(answer)
    assert "14:05" in text and "```" in text  # a code block: Streamlit gives it a copy button


def test_the_example_card_follows_the_template_and_takes_the_local_number():
    assert set(demo.EXAMPLE_CARD) == {"title", "use_when", "do_now", "do_not", "call", "source"}
    text = render.card_markdown(demo.EXAMPLE_CARD, number="999")
    assert "Snakebite" in text and "999" in text and "Do NOT" in text and "IFRC" in text
    assert not render.card_markdown(demo.EXAMPLE_CARD, "999", heading=False).startswith("### ")


def test_a_country_with_one_number_has_no_also_line():
    from ota.tools.emergency import emergency_contacts

    assert render.numbers_markdown(emergency_contacts("MY")).splitlines()[:2] == [
        "### Call 999 (police, ambulance and fire)", "Malaysia"]


# --------------------------------------------------------------------- the screen
def test_usage_statistics_are_off_for_the_wifi_off_test():
    config = (REPO / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "gatherUsageStats = false" in config


def test_the_app_answers_a_message_without_a_browser():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO / "src" / "ota" / "app" / "ui.py"), default_timeout=60).run()
    assert not app.exception
    app.chat_input[0].set_value(URGENT).run()
    assert not app.exception
    shown = "\n".join(element.value for element in app.markdown)
    assert "1. " in shown and "Do NOT" in shown and "999" in shown


# --------------------------------------------------------------------- the laptop's clock goes in the trip profile (Mon 26 Oct)
def test_with_clock_adds_the_date_and_time_without_changing_the_form():
    from datetime import datetime

    from ota.app.profile import with_clock

    form = {"country": "NP", "group_size": 4}
    result = with_clock(form, now=datetime(2026, 10, 24, 16, 5, 59))
    assert result == {"country": "NP", "group_size": 4, "date": "2026-10-24", "time": "16:05"}
    assert form == {"country": "NP", "group_size": 4}  # the form itself is not changed


def test_with_clock_keeps_a_date_or_time_the_person_typed():
    from datetime import datetime

    from ota.app.profile import with_clock

    result = with_clock({"time": "18:30"}, now=datetime(2026, 10, 24, 16, 5))
    assert result == {"date": "2026-10-24", "time": "18:30"}


def test_the_clock_reaches_the_trip_details_line():
    from datetime import datetime

    from ota.agent import prompt
    from ota.app.profile import with_clock

    line = prompt.trip_line(with_clock({"country": "JP"}, now=datetime(2026, 7, 3, 9, 0)))
    assert line == "Trip details: Japan (JP), date 2026-07-03, local time 09:00."


# --------------------------------------------------------------------- T3: the five items (Nixon)
def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(REPO / "src" / "ota" / "app" / "ui.py"), default_timeout=60).run()


def test_the_trip_form_leaves_out_empty_fields():
    from ota.app.profile import from_form

    form = {"country": "NP", "region": " ", "terrain": "alpine trail", "altitude_m": 3000, "group_size": None,
            "lat": 28.4, "lon": 83.8}
    assert from_form(form) == {"country": "NP", "terrain": "alpine trail", "altitude_m": 3000, "lat": 28.4, "lon": 83.8}
    assert from_form({"country": "", "region": "", "lat": None, "lon": None}) == {}  # no Trip details line


def test_the_trip_form_sends_lat_and_lon_together_or_not_at_all():
    from ota.app.profile import from_form

    assert from_form({"country": "NP", "lat": 28.4, "lon": None}) == {"country": "NP"}
    assert from_form({"lat": 0.0, "lon": 0.0}) == {"lat": 0.0, "lon": 0.0}  # zero is a place, not an empty field


def test_the_filled_in_form_reaches_the_assistant(monkeypatch):
    from ota.agent import prompt as prompt_module

    seen = []
    monkeypatch.setattr(demo.DemoAssistant, "answer", lambda self, text, profile=None: seen.append(profile) or
                        demo.DemoAssistant._answer("ROUTINE", ["x"], [], [], evacuate=None))
    app = _app()
    app.selectbox(key="country").set_value("NP").run()
    app.selectbox(key="place").set_value("Ghorepani / Poon Hill")
    app.selectbox(key="terrain").set_value("alpine trail")
    for key, value in (("altitude_m", 3000), ("group_size", 4)):
        app.number_input(key=key).set_value(value)
    app.text_input(key="time").set_value("7:30")
    app.run()
    app.chat_input[0].set_value("blister on my heel").run()
    assert not app.exception
    line = prompt_module.trip_line(seen[-1])
    assert line.startswith("Trip details: Nepal (NP), Ghorepani / Poon Hill, alpine trail at about 3,000 m, "
                           "lat 28.40 lon 83.70, group of 4, date ")
    assert line.endswith(", local time 07:30.")  # the typed time wins over the laptop's clock


def test_somewhere_else_takes_typed_coordinates(monkeypatch):
    seen = []
    monkeypatch.setattr(demo.DemoAssistant, "answer", lambda self, text, profile=None: seen.append(profile) or
                        demo.DemoAssistant._answer("ROUTINE", ["x"], [], [], evacuate=None))
    app = _app()
    app.selectbox(key="country").set_value("NP").run()
    app.selectbox(key="place").set_value(places.OTHER).run()
    app.text_input(key="region").set_value("Mardi Himal")
    app.number_input(key="lat").set_value(28.45)
    app.run()
    assert app.warning and "both latitude and longitude" in app.warning[0].value
    app.number_input(key="lon").set_value(83.9).run()
    assert not app.warning
    app.chat_input[0].set_value("blister").run()
    assert {k: seen[-1][k] for k in ("region", "lat", "lon")} == {"region": "Mardi Himal", "lat": 28.45, "lon": 83.9}


def test_changing_country_clears_the_place():
    app = _app()
    app.selectbox(key="country").set_value("JP").run()
    app.selectbox(key="place").set_value("Kamikochi").run()
    app.selectbox(key="country").set_value("MY").run()
    assert not app.exception
    assert app.selectbox(key="place").value is None
        assert "Kinabalu Park (Timpohon Gate)" in app.selectbox(key="place").options


@pytest.mark.parametrize("typed, kept", [("16:05", "16:05"), ("7:30", "07:30"), ("07.30", "07:30"),
                                         ("25:00", None), ("4pm", None), ("", None)])
def test_a_typed_time_is_kept_only_when_it_is_a_time(typed, kept):
    from ota.app.profile import from_form

    assert from_form({"time": typed}).get("time") == kept


# Rough boxes around each country: a place outside its box has a typo in its coordinates.
BOXES = {"NP": (26.3, 30.5, 80.0, 88.3), "MY": (0.8, 7.5, 99.6, 119.3), "JP": (24.0, 45.6, 122.9, 146.0)}


@pytest.mark.parametrize("country", sorted(places.PLACES))
def test_every_place_is_inside_its_country(country):
    south, north, west, east = BOXES[country]
    for name, (lat, lon) in places.PLACES[country].items():
        assert south <= lat <= north and west <= lon <= east, name


def test_the_emergency_button_shows_the_cards_with_the_trip_countrys_number():
    app = _app()
    assert [b.label for b in app.button] == ["🚨 Emergency"]
    app.selectbox(key="country").set_value("NP").run()
    app.button[0].click().run()
    assert not app.exception
    numbers = app.error[0].value
    assert numbers.startswith("### Call 102 (ambulance)\n")  # the number to call first, in large type
    assert "police **100**" in numbers and "tourist police **1144**" in numbers and "fire **101**" in numbers
    expander_labels = [e.label for e in app.expander]
    real_titles = [
        "Heat Illness (Heat Stroke)", "Dehydration", "Hypothermia",
        "Lightning Strike", "Stings and Severe Allergic Reaction (Anaphylaxis)",
        "Severe Bleeding", "Sprains and Suspected Fractures", "Head Injury",
    ]
    assert any(t in expander_labels for t in real_titles), (
        f"No real card titles in expanders: {expander_labels}"
    )
    card = next(m.value for m in app.markdown if m.value.startswith("*Use when:*"))  # the title isn't repeated
    assert "**Call:** 102 (ambulance)" in card and "Do NOT" in card
    app.button[0].click().run()  # Close
    assert [b.label for b in app.button] == ["🚨 Emergency"]


def test_without_a_country_the_cards_say_to_call_the_local_number():
    app = _app()
    app.button[0].click().run()
    assert "local emergency number" in app.error[0].value
    assert any("**Call:** your local emergency number" in m.value for m in app.markdown)


def test_the_screen_says_it_is_offline():
    app = _app()
    assert any("badge[" in m.value and "no network" in m.value for m in app.markdown)


def test_sources_show_title_and_section_instead_of_the_chunk_id():
    pieces = {"ifrc2025_s05_c03": {"title": "IFRC Guidelines 2025", "section": "Snakebites: First aid steps"}}
    text = render.answer_markdown({**ANSWER, "citations": ["ifrc2025_s05_c03", "ifrc2025_s05_c03", "who_x"]}, pieces)
    assert "- IFRC Guidelines 2025, Snakebites: First aid steps" in text
    assert "ifrc2025_s05_c03" not in text
    assert "- who_x" in text  # not a known piece: shown as it is
    assert text.count("Snakebites") == 1  # cited twice, listed once


def test_the_source_lookup_reads_the_pieces_file(tmp_path):
    import json

    from ota.app import sources

    path = tmp_path / "chunks_400.jsonl"
    piece = {"chunk_id": "c1", "source_id": "ifrc2025", "title": "T", "section": "Burns: Steps", "char_start": 0,
             "char_end": 9, "country": None, "text": "…"}
    path.write_text(json.dumps(piece) + "\n", encoding="utf-8")
    assert sources.lookup(["c1", "c2"], path) == {"c1": {"title": "T", "section": "Burns: Steps"}}
    assert sources.lookup(["c1"], tmp_path / "missing.jsonl") == {}  # no pieces on this laptop: bare ids


def test_the_casualty_report_is_plain_lines_with_the_sms_first():
    report = {"time_of_incident": "14:05", "mechanism": "fall 3 m", "injuries_or_illness": "broken lower leg",
              "signs": {"conscious": "alert", "breathing": "unknown", "notes": ""}, "treatment_given": ["splint"],
              "location": {"description": "below the pass", "lat": 28.4, "lon": 83.8}, "group_size": 4, "needs": ""}
    text = render.report_text({"report": report, "text": "14:05 fall 3 m; broken lower leg"})
    assert text.splitlines()[0] == "14:05 fall 3 m; broken lower leg"
    assert "Signs: conscious alert, breathing unknown" in text
    assert "Location: below the pass (GPS 28.40000, 83.80000)" in text
    assert "Needs" not in text and "{" not in text
    shown = render.answer_markdown({**ANSWER, "casualty_report": report})
    assert "```\nTime: 14:05\n" in shown  # in a code block: Streamlit gives it a copy button


def test_without_a_country_the_form_asks_for_one():
    app = _app()
    assert any("right emergency number" in caption.value for caption in app.caption)


def test_with_a_country_the_form_stops_asking():
    app = _app()
    app.selectbox(key="country").set_value("NP").run()
    assert not any("right emergency number" in caption.value for caption in app.caption)
