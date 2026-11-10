"""The look of the answer screen (Nixon): the label's coloured box, the sources in small type, the empty-screen hint."""

from __future__ import annotations

from pathlib import Path

import pytest

from ota.app import render

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def demo_assistant(monkeypatch):
    """Run on demo.py's answers: no Ollama, model or classifier on the test machine."""
    monkeypatch.setenv("OTA_ASSISTANT", "demo")


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(REPO / "src" / "ota" / "app" / "ui.py"), default_timeout=60).run()


def test_an_answers_label_goes_in_a_box_coloured_by_the_label_and_its_sources_in_small_type():
    app = _app()
    app.chat_input[0].set_value("Snake bit my ankle, Malaysia, 2 hours from the trailhead").run()
    assert not app.exception
    boxes = [element.value for element in (*app.error, *app.warning, *app.success, *app.info)]
    assert any(value.startswith("**🟠 URGENT**") for value in boxes)  # the answer's own line, in the orange box
    assert any(element.value.startswith("**Sources**") for element in app.caption)
    assert app.session_state.messages[-1]["content"].startswith("**🟠 URGENT**")  # what is kept is still plain Markdown


def test_each_label_has_its_own_box():
    import streamlit as st

    from ota.app import ui

    assert set(ui.BOXES) == {badge[0] for badge in render.BADGES.values()}  # one box for each label in render.BADGES
    assert ui.BOXES["🔴"] is st.error and ui.BOXES["🟢"] is st.success


def test_the_empty_screen_says_what_to_type():
    app = _app()
    assert any("Describe what is happening" in element.value for element in app.caption)
    app.chat_input[0].set_value("Snake bite on my ankle in Malaysia").run()
    assert not any("Describe what is happening" in element.value for element in app.caption)
