"""The app screen (team plan T3) and the stand-in assistant it runs on until the model is wired in."""
from pathlib import Path

import pytest

from ota.agent import prompt
from ota.app import demo, places, render

REPO = Path(__file__).resolve().parents[1]
EMERGENCY = "My friend is shivering hard and slurring his words, we're at about 3,000 m in Nepal and it's getting dark."
URGENT = "Snake bit my ankle 10 minutes ago, Malaysia, about 2 hours from the trailhead."
PLANNING = "3-day trek in Japan in July, how much water should 4 of us carry and how bad is the heat risk?"


@pytest.fixture(autouse=True)
def demo_assistant(monkeypatch):
    """The screen tests run on demo.py's answers: no Ollama, model or classifier on the test machine."""
    monkeypatch.setenv("OTA_ASSISTANT", "demo")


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

    from ota.app.trip import with_clock

    form = {"country": "NP", "group_size": 4}
    result = with_clock(form, now=datetime(2026, 10, 24, 16, 5, 59))
    assert result == {"country": "NP", "group_size": 4, "date": "2026-10-24", "time": "16:05"}
    assert form == {"country": "NP", "group_size": 4}  # the form itself is not changed


def test_with_clock_keeps_a_date_or_time_the_person_typed():
    from datetime import datetime

    from ota.app.trip import with_clock

    result = with_clock({"time": "18:30"}, now=datetime(2026, 10, 24, 16, 5))
    assert result == {"date": "2026-10-24", "time": "18:30"}


def test_the_clock_reaches_the_trip_details_line():
    from datetime import datetime

    from ota.agent import prompt
    from ota.app.trip import with_clock

    line = prompt.trip_line(with_clock({"country": "JP"}, now=datetime(2026, 7, 3, 9, 0)))
    assert line == "Trip details: Japan (JP), date 2026-07-03, local time 09:00."


# --------------------------------------------------------------------- T3: the five items (Nixon)
def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(REPO / "src" / "ota" / "app" / "ui.py"), default_timeout=60).run()


def test_the_trip_form_leaves_out_empty_fields():
    from ota.app.trip import from_form

    form = {"country": "NP", "region": " ", "terrain": "alpine trail", "altitude_m": 3000, "group_size": None,
            "lat": 28.4, "lon": 83.8}
    assert from_form(form) == {"country": "NP", "terrain": "alpine trail", "altitude_m": 3000, "lat": 28.4, "lon": 83.8}
    assert from_form({"country": "", "region": "", "lat": None, "lon": None}) == {}  # no Trip details line


def test_the_trip_form_sends_lat_and_lon_together_or_not_at_all():
    from ota.app.trip import from_form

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
    assert "Kinabalu Park" in app.selectbox(key="place").options


@pytest.mark.parametrize("typed, kept", [("16:05", "16:05"), ("7:30", "07:30"), ("07.30", "07:30"),
                                         ("25:00", None), ("4pm", None), ("", None)])
def test_a_typed_time_is_kept_only_when_it_is_a_time(typed, kept):
    from ota.app.trip import from_form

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


EVERY_NUMBER = "Malaysia 999 · Nepal 102 (ambulance) · Japan 119 (fire and ambulance)"


def test_without_a_country_the_cards_give_every_countrys_number():
    app = _app()
    app.button[0].click().run()
    assert EVERY_NUMBER in app.error[0].value
    assert any(f"**Call:** {EVERY_NUMBER}" in m.value for m in app.markdown)


def test_without_a_country_a_serious_message_shows_every_countrys_number_at_once():
    app = _app()
    app.chat_input[0].set_value("Snake bite on my friend's leg, it's swelling").run()
    assert not app.exception
    assert any(EVERY_NUMBER in error.value and "Set the country" in error.value for error in app.error)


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


# --------------------------------------------------------------------- the assistant on the screen (Joshua, 4 Nov)
def test_a_serious_message_opens_the_emergency_pop_up_before_the_answer():
    app = _app()
    app.selectbox(key="country").set_value("JP").run()
    app.chat_input[0].set_value("Snake bite on my friend's leg, it's swelling").run()
    assert not app.exception
    assert any("Call 119 (fire and ambulance) now." in error.value for error in app.error)
    assert any(caption.value == "Tap a card to open it" for caption in app.caption)  # the pop-up opened by itself
    titles = [expander.label for expander in app.expander]
    assert all(card["title"] in titles for card in ui_cards())
    shown = "\n".join(element.value for element in app.markdown)
    assert "1. " in shown and "119" in shown


def test_a_calm_message_gets_no_instant_line():
    app = _app()
    app.chat_input[0].set_value("How do I look after a blister on day 2?").run()
    assert not app.exception and not app.error


def test_when_the_model_cant_answer_the_number_stays(monkeypatch):
    from ota.app import assistant

    def no_answer(self, text, profile, router=None, on_step=None):
        return assistant.Reply(None, router, "MY", [], "Ollama isn't running on this machine", 1.0)

    monkeypatch.setattr(assistant.DemoAdapter, "reply", no_answer)
    app = _app()
    app.chat_input[0].set_value("Snake bite on my ankle in Malaysia").run()
    assert not app.exception
    shown = "\n".join(element.value for element in (*app.markdown, *app.error, *app.warning))  # the label line is in a box
    assert "Call 999 (police, ambulance and fire) now." in shown
    assert "couldn't answer this time (Ollama isn't running on this machine)" in shown
    assert "button below" in shown
    assert any(b.label == "Open the emergency cards" for b in app.button)  # no card fits "snake bite"


def test_the_fallback_for_a_calm_message_says_to_ask_again():
    text = render.failure_markdown(None, None, "the model's answer wasn't in the answer format")
    assert text.startswith("The assistant couldn't answer") and "other words" in text



def test_no_app_module_hides_a_standard_library_one():
    """streamlit run puts src/ota/app first on the import path, so an app module named like a standard one
    replaces it everywhere: profile.py broke cProfile, and with it transformers, the search and the model (4 Nov)."""
    import sys

    names = {path.stem for path in (REPO / "src" / "ota" / "app").glob("*.py")}
    assert not names & set(sys.stdlib_module_names)


def ui_cards():
    from ota.guardrails.cards import CARDS

    return CARDS


def test_a_calm_message_doesnt_open_the_pop_up():
    app = _app()
    app.chat_input[0].set_value("How do I look after a blister on day 2?").run()
    assert not any(caption.value == "Tap a card to open it" for caption in app.caption)


def test_the_pop_up_closes_with_its_own_x_and_has_no_close_button():
    app = _app()
    app.button[0].click().run()
    assert [b.label for b in app.button] == ["🚨 Emergency"]


# --------------------------------------------------------------------- a serious chat, and starting a new one (row 129)
COLLAPSE = "My friend collapsed and isn't breathing"
FOLLOW_UP = "how do i do chest compressions"


def _popup_open(app) -> bool:
    return any(caption.value == "Tap a card to open it" for caption in app.caption)


def test_a_calm_follow_up_in_a_serious_chat_stays_serious():
    app = _app()
    app.selectbox(key="country").set_value("NP").run()
    app.chat_input[0].set_value(COLLAPSE).run()
    app.chat_input[0].set_value(FOLLOW_UP).run()
    assert not app.exception
    assert _popup_open(app)  # opened again by itself
    assert any("Kept from earlier in this chat" in caption.value for caption in app.caption)
    assert any("Call 102 (ambulance) now." in error.value for error in app.error)
    last = app.session_state.messages[-1]["content"]
    assert last.startswith("**🔴 EMERGENCY**") and "1. Call 102 (ambulance) now." in last  # the answer was raised


def test_a_new_chat_clears_the_messages_and_the_serious_state():
    app = _app()
    app.chat_input[0].set_value(COLLAPSE).run()
    assert any("treated as" in caption.value for caption in app.caption)
    next(b for b in app.button if b.label == "Start a new chat").click().run()
    assert app.session_state.messages == [] and "serious" not in app.session_state
    assert [b.label for b in app.button] == ["🚨 Emergency"]
    app.chat_input[0].set_value(FOLLOW_UP).run()
    assert not _popup_open(app) and not app.error


def test_the_cpr_card_comes_first_in_the_pop_up():
    app = _app()
    app.button[0].click().run()
    assert app.expander[1].label == "Not Breathing (CPR)"  # [0] is Trip details


# --------------------------------------------------------------------- the card that fits opens first (row 130)
@pytest.mark.parametrize("text, titles", [
    ("My friend collapsed and isn't breathing", ["Not Breathing (CPR)"]),
    ("how do i do chest compressions", ["Not Breathing (CPR)"]),
    ("He’s not breathing", ["Not Breathing (CPR)"]),
    ("Stung by a wasp and her throat is swelling", ["Stings and Severe Allergic Reaction (Anaphylaxis)"]),
    ("Fell and hit his head, now confused", ["Head Injury"]),
    ("Deep cut on the leg, it won't stop bleeding", ["Severe Bleeding"]),
    ("She collapsed and is bleeding from the head", ["Not Breathing (CPR)", "Severe Bleeding"]),
    ("Shivering hard after the river crossing", ["Hypothermia"]),
    ("Twisted my ankle on the descent", ["Sprains and Suspected Fractures"]),
])
def test_a_message_finds_the_cards_that_fit(text, titles):
    from ota.app import card_finder

    assert card_finder.matching(text) == titles


@pytest.mark.parametrize("text", ["How do I look after a blister on day 2?", "a stingy cook and cold beer",
                                  "how much water for 4 people"])
def test_a_message_that_fits_no_card_opens_none(text):
    from ota.app import card_finder

    assert card_finder.matching(text) == []


def test_every_finder_key_is_a_card_title_in_card_order():
    from ota.app import card_finder

    order = [card["title"] for card in ui_cards()]
    assert [title for title in order if title in card_finder.PATTERNS] == list(card_finder.PATTERNS)


def _open_cards(app) -> list[str]:
    return [expander.label for expander in app.expander if expander.proto.expanded]


def test_the_card_that_fits_opens_first_and_the_answer_points_to_it():
    app = _app()
    app.chat_input[0].set_value("Stung by a wasp and now wheezing").run()  # "wheezing" is a red flag
    assert not app.exception
    assert _open_cards(app) == ["Stings and Severe Allergic Reaction (Anaphylaxis)"]
    assert app.expander[1].label == "Stings and Severe Allergic Reaction (Anaphylaxis)"  # [0] is Trip details
    assert any(b.label == "Open the full steps: Stings and Severe Allergic Reaction (Anaphylaxis)" for b in app.button)


def test_the_button_under_an_answer_opens_its_card_later_in_the_chat():
    app = _app()
    app.chat_input[0].set_value(COLLAPSE).run()
    app.chat_input[0].set_value("Twisted my ankle on the descent").run()  # the chat stays serious, a new problem
    buttons = [b.label for b in app.button]
    assert buttons.count("Open the full steps: Not Breathing (CPR)") == 1
    assert "Open the full steps: Sprains and Suspected Fractures" in buttons  # the current problem only (row 133)
    next(b for b in app.button if b.label == "Open the full steps: Not Breathing (CPR)").click().run()
    assert not app.exception
    assert _open_cards(app) == ["Not Breathing (CPR)"]  # that answer's card, not the chat's later ones


def test_a_calm_answer_gets_no_cards_button():
    app = _app()
    app.chat_input[0].set_value("How do I look after a blister on day 2?").run()
    assert not any(b.label.startswith("Open the") for b in app.button)


def test_the_chats_card_stays_open_for_the_emergency_button_until_a_new_chat():
    app = _app()
    app.chat_input[0].set_value(COLLAPSE).run()
    app.button[0].click().run()  # the Emergency button, later in the same chat
    assert _open_cards(app) == ["Not Breathing (CPR)"]
    next(b for b in app.button if b.label == "Start a new chat").click().run()
    app.button[0].click().run()
    assert _open_cards(app) == []


def test_the_cards_button_names_the_cards_or_all_of_them():
    assert render.cards_button_label([]) == "Open the emergency cards"
    assert render.cards_button_label(["Hypothermia"]) == "Open the full steps: Hypothermia"
    assert render.cards_button_label(["A", "B"]) == "Open the full steps: A + B"


@pytest.mark.parametrize("section, titles", [
    ("Dehydration: Introduction", ["Dehydration"]),
    ("Hyperthermia: First aid steps", ["Heat Illness (Heat Stroke)"]),
    ("Unresponsive and abnormal breathing (adolescent and adult): Key action", ["Not Breathing (CPR)"]),
    ("Insect bites or stings: Other insect bite or sting", ["Stings and Severe Allergic Reaction (Anaphylaxis)"]),
    ("Fractures, sprains and strains: First aid steps", ["Sprains and Suspected Fractures"]),
    ("Spinal injury: Guidelines", ["Head Injury"]),
    ("US National Weather Service, Lightning Safety", ["Lightning Strike"]),
    ("Nosebleeds: First aid steps", []),
    ("Chest and abdomen injuries: First aid steps", []),
])
def test_cited_section_names_find_their_card(section, titles):
    from ota.app import card_finder

    assert card_finder.matching(section) == titles


def test_a_misspelt_message_finds_its_card_through_what_the_answer_cites(monkeypatch):
    from ota.app import assistant

    def cites_dehydration(self, text, profile, router=None, on_step=None):
        answer = {"triage": "URGENT", "steps": ["Give the person plenty of fluids to drink as tolerated."],
                  "warnings": [], "citations": ["IFRC 2025, Dehydration: Introduction"],
                  "evacuate": {"recommended": True, "reason": "Severe dehydration needs care."}, "casualty_report": None}
        return assistant.Reply(answer, router, None, [], None, 1.0)

    monkeypatch.setattr(assistant.DemoAdapter, "reply", cites_dehydration)
    app = _app()
    app.chat_input[0].set_value("i am severely dyhrdrated").run()
    assert not app.exception
    assert any(b.label == "Open the full steps: Dehydration" for b in app.button)


def test_a_new_problem_replaces_the_cards_and_a_vague_follow_up_keeps_them():
    app = _app()
    app.chat_input[0].set_value(COLLAPSE).run()
    app.chat_input[0].set_value("i just fell on a blade and i am bleeding").run()
    assert _open_cards(app) == ["Severe Bleeding"]
    app.chat_input[0].set_value("what do i do now?").run()  # names no problem: still the bleeding
    assert _open_cards(app) == ["Severe Bleeding"]
    assert app.session_state.messages[-1]["cards"] == ["Severe Bleeding"]


# --------------------------------------------------------------------- OTA_ENGINE (Nixon, T7)
def test_engine_is_langgraph_unless_the_loop_is_asked_for(monkeypatch):
    """LangGraph is the default since project log row 185; ``OTA_ENGINE=loop`` goes back."""
    from ota.agent import graph, loop
    from ota.app import assistant

    monkeypatch.delenv("OTA_ENGINE", raising=False)
    assert assistant.engine() is graph
    monkeypatch.setenv("OTA_ENGINE", "loop")
    assert assistant.engine() is loop
    monkeypatch.setenv("OTA_ENGINE", "langgraph")
    assert assistant.engine() is graph
    monkeypatch.setenv("OTA_ENGINE", "nope")
    with pytest.raises(ValueError):
        assistant.engine()


# --------------------------------------------------------------------- OTA_TOOLS (row 186)
def test_tools_mode_is_mcp_unless_direct_is_asked_for(monkeypatch):
    from ota.app import assistant

    monkeypatch.delenv("OTA_TOOLS", raising=False)
    assert assistant.tools_mode() == "mcp"
    monkeypatch.setenv("OTA_TOOLS", "direct")
    assert assistant.tools_mode() == "direct"
    monkeypatch.setenv("OTA_TOOLS", "mcp")
    assert assistant.tools_mode() == "mcp"
    monkeypatch.setenv("OTA_TOOLS", "nope")
    with pytest.raises(ValueError):
        assistant.tools_mode()


@pytest.mark.parametrize("setting, expected", [(None, "mcp"), ("mcp", "mcp"), ("direct", "direct")])
def test_assistant_load_picks_the_tools_and_warms_them_up(monkeypatch, setting, expected):
    """``Assistant.load`` uses the MCP tool server unless ``OTA_TOOLS=direct``, and runs the warm-up search through
    whichever it picked, so a missing index stops the load in both cases instead of failing on the first message."""
    from types import SimpleNamespace

    from ota.agent import prompt
    from ota.app import assistant
    from ota.eval import harness, variants
    from ota.guardrails import classifier
    from ota.tools import mcp_client

    class FakeMcpTools:
        def __init__(self, pieces):
            self.pieces = pieces

        def __enter__(self):
            return "mcp"

    warmed = []
    if setting is None:
        monkeypatch.delenv("OTA_TOOLS", raising=False)
    else:
        monkeypatch.setenv("OTA_TOOLS", setting)
    monkeypatch.setattr(mcp_client, "McpTools", FakeMcpTools)
    monkeypatch.setattr(harness, "pieces_file", lambda: Path("pieces.jsonl"))
    monkeypatch.setattr(harness, "tools_for", lambda pieces: "direct")
    monkeypatch.setattr(harness, "warm_up", lambda tools, item: warmed.append(tools))
    monkeypatch.setattr(variants, "load_variant", lambda name: SimpleNamespace(
        prompt="default", budgets={"max_steps": 6, "max_retrieval_calls": 3}, label="fake"))
    monkeypatch.setattr(variants, "make_backend", lambda variant: object())
    monkeypatch.setattr(classifier.TriageClassifier, "load", classmethod(lambda cls, path, threads=1: None))
    monkeypatch.setattr(prompt, "system_messages", lambda name: [])

    helper = assistant.Assistant.load()
    assert helper.tools == expected
    assert warmed == [expected]


def test_a_failed_load_stops_the_mcp_tool_server(monkeypatch):
    """ui.py tries the load again on the next message, so a failure after the server started must not leave it running."""
    from types import SimpleNamespace

    from ota.app import assistant
    from ota.eval import harness, variants
    from ota.guardrails import classifier
    from ota.tools import mcp_client

    closed = []

    class FakeMcpTools:
        def __init__(self, pieces):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            closed.append(True)

    def no_router(cls, path, threads=1):
        raise FileNotFoundError(path)

    monkeypatch.delenv("OTA_TOOLS", raising=False)
    monkeypatch.setattr(mcp_client, "McpTools", FakeMcpTools)
    monkeypatch.setattr(harness, "pieces_file", lambda: Path("pieces.jsonl"))
    monkeypatch.setattr(harness, "warm_up", lambda tools, item: None)
    monkeypatch.setattr(variants, "load_variant", lambda name: SimpleNamespace(
        prompt="default", budgets={"max_steps": 6, "max_retrieval_calls": 3}, label="fake"))
    monkeypatch.setattr(classifier.TriageClassifier, "load", classmethod(no_router))

    with pytest.raises(FileNotFoundError):
        assistant.Assistant.load()
    assert closed == [True]


# --------------------------------------------------------------------- GPS button (Darren, F9)
def test_gps_coordinates_appear_in_emergency_panel():
    app = _app()
    app.session_state["lat"] = 27.8000
    app.session_state["lon"] = 86.7100
    app.button[0].click().run()
    assert any("GPS position for rescuers" in c.value and "27.8000, 86.7100" in c.value for c in app.caption)


def test_gps_fix_from_query_params_updates_form():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO / "src" / "ota" / "app" / "ui.py"), default_timeout=30)
    app.query_params["gps_lat"] = "27.8100"
    app.query_params["gps_lon"] = "86.7000"
    app.run()
    assert not app.exception
    assert app.session_state.get("country") == "NP"
    assert app.session_state.get("place") == "Namche Bazaar"



# --------------------------------------------------------------------- screen fixes after the 11 Nov phone check (row 187)
FORECAST = ("We're doing a 3-day trek in Japan in July, about 7 hours a day at a moderate pace. The forecast says "
            "32 degrees and 75% humidity. How much water should the 4 of us carry, and how bad is the heat risk?")


def test_the_screen_code_has_no_bare_expression_streamlit_would_print():
    """Streamlit "magic" st.writes any expression statement that isn't a plain call, so the one-line
    ``show(...) if ... else st.markdown(...)`` printed st.markdown's help under every past message (11 Nov)."""
    import ast

    for path in (REPO / "src" / "ota" / "app").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and not isinstance(node.value, (ast.Call, ast.Constant, ast.Await,
                                                                         ast.Yield, ast.YieldFrom)):
                pytest.fail(f"{path.name}:{node.lineno} is an expression Streamlit would print")


def test_a_past_message_shows_no_streamlit_help():
    app = _app()
    app.chat_input[0].set_value("How do I look after a blister on day 2?").run()
    app.chat_input[0].set_value("And on day 3?").run()  # redraws the first exchange from the history
    assert not app.exception
    assert not [element for element in app if type(element).__name__ == "Help"]


@pytest.mark.parametrize("text, tools", [
    (PLANNING, ["water_plan", "heat_index"]),
    ("How cold is it going to feel on the ridge tonight with this wind?", ["wind_chill"]),
    ("How much water should we take for tomorrow's walk?", ["water_plan"]),
    ("It's 33 °C, how hot will it feel on the trail?", ["heat_index"]),            # no humidity
    ("-5 °C up there, how cold will it feel?", ["wind_chill"]),                     # no wind speed
    ("How much water for a 6 hour hike? I carry 2 litres.", ["water_plan"]),       # no temperature
])
def test_a_question_without_the_figures_gets_told_what_to_add(text, tools):
    from ota.app import hints

    assert hints.missing_figures(text, ran=[]) == tools


@pytest.mark.parametrize("text", [
    FORECAST,
    "Two of us are doing a six-hour walk tomorrow and the forecast says 30 °C. How many litres of water should we carry?",
    "My friend fell into cold water and is shivering",       # not a question about the tool
    "The water from the stove is too hot to drink",          # too hot, but not the weather
    "How do I treat water from a stream?",                   # water, but not how much
    "How many tablets should I use for a liter of water at this altitude?",                    # triage-0461
    "I'm not sure about battery life, maintenance, and how many liters I can treat per day.",  # triage-0469
])
def test_no_hint_when_the_figures_are_there_or_the_tools_dont_fit(text):
    from ota.app import hints

    assert hints.missing_figures(text, ran=[]) == []


def test_no_hint_for_a_tool_that_ran():
    from ota.app import hints

    assert hints.missing_figures(PLANNING, ran=["search_manuals", "water_plan"]) == ["heat_index"]


def _answer(steps, triage="NON_MEDICAL", citations=()):
    return {"triage": triage, "steps": steps, "warnings": [], "citations": list(citations),
            "evacuate": {"recommended": False, "reason": ""}, "casualty_report": None}


def test_the_note_names_the_missing_figures_and_never_shows_on_a_serious_answer():
    from ota.app import hints

    note = hints.note(PLANNING, _answer([prompt.NOT_COVERED]), ran=["search_manuals"], serious=False)
    assert note.startswith("💡") and "hours of walking" in note and "humidity" in note
    assert hints.note(PLANNING, _answer([prompt.NOT_COVERED]), ran=[], serious=True) is None


def test_a_not_covered_answer_points_to_the_emergency_button():
    from ota.app import hints

    note = hints.note("Can I eat this mushroom?", _answer([prompt.NOT_COVERED, prompt.NOT_COVERED_FOLLOW_UP], "ROUTINE"),
                      ran=["search_manuals"], serious=False)
    assert "Emergency" in note
    assert hints.note("Blister care?", _answer(["Cover it with a plaster."], "ROUTINE"), ran=[], serious=False) is None


def test_the_hint_shows_under_the_answer_and_stays_in_the_chat(monkeypatch):
    from ota.app import assistant

    def not_covered(self, text, profile, router=None, on_step=None):
        on_step("search_manuals", {"query": "water"})
        return assistant.Reply(_answer([prompt.NOT_COVERED]), router, "JP", [], None, 1.0)

    monkeypatch.setattr(assistant.DemoAdapter, "reply", not_covered)
    app = _app()
    app.chat_input[0].set_value(PLANNING).run()
    assert not app.exception
    shown = "\n".join(element.value for element in app.markdown)
    assert "hours of walking" in shown and "humidity" in shown
    assert "hours of walking" in app.session_state.messages[-1]["content"]


def test_the_note_comes_before_the_sources():
    text = render.answer_markdown(_answer(["x"], citations=["c1"]), {}, note="💡 note")
    assert text.index("💡 note") < text.index("**Sources**")


def test_a_source_whose_section_is_its_title_is_named_once():
    title = "CDC Yellow Book 2026: High-Altitude Travel and Altitude Illness"
    assert render.source_name("c", {"c": {"title": title, "section": title}}) == title
    assert render.source_name("c", {"c": {"title": "IFRC", "section": "Hypothermia"}}) == "IFRC, Hypothermia"


def test_the_instant_box_says_it_is_the_first_check():
    app = _app()
    app.selectbox(key="country").set_value("JP").run()
    app.chat_input[0].set_value("Snake bite on my friend's leg, it's swelling").run()
    assert any(e.value.startswith("First check, before the answer:") and "Call 119" in e.value for e in app.error)


def test_the_form_says_device_not_laptop():
    app = _app()
    assert not any("laptop" in caption.value for caption in app.caption)
