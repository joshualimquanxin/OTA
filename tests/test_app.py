"""The app screen (team plan T3) and the stand-in assistant it runs on until the model is wired in."""
from pathlib import Path

import pytest

from ota.agent import prompt
from ota.app import demo, render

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
