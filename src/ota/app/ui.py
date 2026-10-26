"""The app screen (team plan T3, Nixon): a phone-width chat that runs with Wi-Fi off.

    streamlit run src/ota/app/ui.py

Today every message goes through the stand-in assistant in ``demo.py``. When the real
assistant is ready, the one import below changes and nothing else does. The parts marked
"T3 (Nixon)" are the five items of task T3.
"""

from __future__ import annotations

import streamlit as st

from ota.app import render
from ota.app.profile import with_clock
from ota.app.demo import DemoAssistant as Assistant  # Joshua swaps this for the real assistant (one line)
from ota.tools.emergency import CONTACTS

PHONE_WIDTH_CSS = "<style>.block-container {max-width: 430px; padding-top: 1.5rem;}</style>"
COUNTRIES = {"": "Not set", **{code: entry["country"] for code, entry in CONTACTS.items()}}


def trip_profile() -> dict:
    """T3 (Nixon): the trip details form (country, terrain, altitude, group size), kept in
    st.session_state and shown as a form or in the sidebar. For now, a country picker."""
    code = st.selectbox("Country", list(COUNTRIES), format_func=COUNTRIES.get, index=0)
    return {"country": code or None}


def main() -> None:
    st.set_page_config(page_title="OTA", page_icon="⛑️", layout="centered")
    st.markdown(PHONE_WIDTH_CSS, unsafe_allow_html=True)
    st.title("OTA")
    st.caption("Offline Trail Assistant · example answers until the model is wired in")
    # T3 (Nixon): an "offline" badge here (st.badge or a coloured caption) that says no network is used.

    profile = trip_profile()
    # T3 (Nixon): a big red Emergency button (st.button(..., type="primary")) that shows the
    # emergency cards at once (render.card_markdown) with the local number from emergency_contacts.

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    text = st.chat_input("What's happening?")
    if text:
        st.session_state.messages.append({"role": "user", "content": text})
        with st.chat_message("user"):
            st.markdown(text)
        answer = Assistant().answer(text, with_clock(profile))  # the laptop's date and time go in the Trip details line
        shown = render.answer_markdown(answer)
        # T3 (Nixon): list the sources under each answer (title and section, not the bare id),
        # and the casualty report's copy button (a code block already has one).
        st.session_state.messages.append({"role": "assistant", "content": shown})
        with st.chat_message("assistant"):
            st.markdown(shown)


main()
