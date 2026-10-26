"""The app screen (team plan T3, Nixon): a phone-width chat that runs with Wi-Fi off.

    streamlit run src/ota/app/ui.py

Today every message goes through the stand-in assistant in ``demo.py``. When the real
assistant is ready, the one import below changes and nothing else does. From the top: the
offline badge, the Emergency button (its cards work without the assistant), the trip details
form, then the chat, with each answer's sources by title and section and the casualty report
in a box with a copy button.
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from ota.app import render, sources
from ota.app.profile import from_form, with_clock
from ota.app.demo import EXAMPLE_CARD
from ota.app.demo import DemoAssistant as Assistant  # Joshua swaps this for the real assistant (one line)
from ota.tools.emergency import CONTACTS, emergency_contacts

# Phone width; a big red Emergency button; code blocks (the casualty report) wrap instead of scrolling sideways.
CSS = """<style>
.block-container {max-width: 430px; padding-top: 1.5rem;}
button[data-testid="stBaseButton-primary"] {background-color: #c62828; border-color: #c62828; min-height: 3.5rem;}
button[data-testid="stBaseButton-primary"]:hover {background-color: #b71c1c; border-color: #b71c1c;}
button[data-testid="stBaseButton-primary"] p {font-size: 1.4rem; font-weight: 700;}
pre, pre code {white-space: pre-wrap !important; word-break: break-word;}
</style>"""
COUNTRIES = {"": "Not set", **{code: entry["country"] for code, entry in CONTACTS.items()}}
TERRAINS = ["alpine trail", "tropical forest", "lowland jungle", "coastal trail"]  # the training data's; others can be typed
CARDS = [EXAMPLE_CARD]  # Darren's eight emergency cards replace this (Drive folder, "emergency cards")


def trip_profile() -> dict:
    """The trip details form (docs/INTERFACES.md, "Trip profile"). Each field keeps its value in
    st.session_state under its key, so the form stays filled in between messages."""
    with st.expander("Trip details", expanded=False):
        st.selectbox("Country", list(COUNTRIES), format_func=COUNTRIES.get, key="country")
        st.text_input("Region", placeholder="e.g. Annapurna", key="region")
        st.selectbox("Terrain", TERRAINS, index=None, placeholder="Choose or type", accept_new_options=True, key="terrain")
        left, right = st.columns(2)
        left.number_input("Altitude (m)", min_value=0, max_value=9000, step=100, value=None, key="altitude_m")
        right.number_input("Group size", min_value=1, max_value=100, step=1, value=None, key="group_size")
        left.number_input("Latitude", min_value=-90.0, max_value=90.0, value=None, format="%.4f", key="lat",
                          help="Degrees, minus for south. From your GPS or map app.")
        right.number_input("Longitude", min_value=-180.0, max_value=180.0, value=None, format="%.4f", key="lon",
                           help="Degrees, minus for west.")
        if (st.session_state.lat is None) != (st.session_state.lon is None):
            st.warning("Give both latitude and longitude, or neither.")
        st.caption(f"Date and time come from this laptop's clock ({datetime.now():%Y-%m-%d %H:%M}) when you send a "
                   "message. Set the clock to the trip's local time so the daylight left is right.")
    return from_form({key: st.session_state.get(key) for key in ("country", "region", "terrain", "altitude_m",
                                                                  "group_size", "lat", "lon")})


def emergency(code: str | None) -> None:
    """The Emergency button, and once pressed, the numbers for the trip's country and the emergency cards.
    None of it needs the assistant, so it works even if the model doesn't."""
    if not st.session_state.get("emergency"):
        st.button("🚨 Emergency", type="primary", width="stretch",
                  on_click=lambda: st.session_state.update(emergency=True))
        return
    contacts = emergency_contacts(code) if code else {"error": "no country"}
    st.error(render.numbers_markdown(contacts))
    for n, card in enumerate(CARDS):
        with st.expander(card["title"], expanded=n == 0):
            st.markdown(render.card_markdown(card, render.call_number(contacts)))
    st.button("Close emergency cards", width="stretch", on_click=lambda: st.session_state.update(emergency=False))


def main() -> None:
    st.set_page_config(page_title="OTA", page_icon="⛑️", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("OTA")
    st.badge("Offline: no network used", icon=":material/wifi_off:", color="green")
    st.caption("Offline Trail Assistant · example answers until the model is wired in")

    top = st.container()  # the Emergency button goes above the form, but needs the form's country
    profile = trip_profile()
    with top:
        emergency(profile.get("country"))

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
        shown = render.answer_markdown(answer, sources.lookup(answer["citations"]))
        st.session_state.messages.append({"role": "assistant", "content": shown})
        with st.chat_message("assistant"):
            st.markdown(shown)


main()
