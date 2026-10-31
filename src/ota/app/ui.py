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

from ota.app import places, render, sources
from ota.app.profile import from_form, typed_time, with_clock
from ota.guardrails.cards import CARDS as _REAL_CARDS
from ota.app.demo import DemoAssistant as Assistant  # Joshua swaps this for the real assistant (one line)
from ota.tools.emergency import CONTACTS, emergency_contacts

# Phone width; a big red Emergency button; code blocks (the casualty report) wrap instead of scrolling
# sideways, and their copy button shows all the time (a phone has no hover) in a row of its own above the text.
CSS = """<style>
.block-container {max-width: 430px; padding-top: 1.5rem;}
button[data-testid="stBaseButton-primary"] {background-color: #c62828; border-color: #c62828; min-height: 3.5rem;}
button[data-testid="stBaseButton-primary"]:hover {background-color: #b71c1c; border-color: #b71c1c;}
button[data-testid="stBaseButton-primary"] p {font-size: 1.4rem; font-weight: 700;}
pre, pre code {white-space: pre-wrap !important; word-break: break-word;}
[data-testid="stCode"] pre {padding-top: 2.6rem !important;}
[data-testid="stCode"] pre code {font-size: 0.8rem;}
[data-testid="stCode"] > pre + div, [data-testid="stCode"] > pre + div * {opacity: 1 !important; visibility: visible !important;}
[data-testid="stHeaderActionElements"] {display: none;}
</style>"""
COUNTRIES = {"": "Not set", **{code: entry["country"] for code, entry in CONTACTS.items()}}
TERRAINS = ["alpine trail", "tropical forest", "lowland jungle", "coastal trail"]  # the training data's; others can be typed
CARDS = _REAL_CARDS  # Darren's eight emergency cards (F5, src/ota/guardrails/cards.py)


def trip_profile() -> dict:
    """The trip details form (docs/INTERFACES.md, "Trip profile"). Each field keeps its value in
    st.session_state under its key, so the form stays filled in between messages. The place picker
    gives the region and its coordinates; "somewhere else" lets the person type them."""
    values = {}
    with st.expander("Trip details", expanded=False):
        values["country"] = st.selectbox("Country", list(COUNTRIES), format_func=COUNTRIES.get, key="country",
                                         on_change=lambda: st.session_state.update(place=None))
        if not values["country"]:
            st.caption("Set your country to get the right emergency number.")
        place = st.selectbox("Place", places.choices(values["country"]), index=None, placeholder="Choose a place",
                             key="place", help="Gives the daylight tool the latitude and longitude.")
        if place == places.OTHER:
            values["region"] = st.text_input("Place name", placeholder="e.g. Mardi Himal", key="region")
            left, right = st.columns(2)
            values["lat"] = left.number_input("Latitude", min_value=-90.0, max_value=90.0, value=None, format="%.4f",
                                              key="lat", help="Degrees, minus for south. From your GPS or map app.")
            values["lon"] = right.number_input("Longitude", min_value=-180.0, max_value=180.0, value=None,
                                               format="%.4f", key="lon", help="Degrees, minus for west.")
            if (values["lat"] is None) != (values["lon"] is None):
                st.warning("Give both latitude and longitude, or neither.")
        elif place:
            values["region"] = place
            values["lat"], values["lon"] = places.PLACES[values["country"]][place]
            st.caption(f"About lat {values['lat']:.2f}, lon {values['lon']:.2f}")
        values["terrain"] = st.selectbox("Terrain", TERRAINS, index=None, placeholder="Choose or type",
                                         accept_new_options=True, key="terrain")
        left, right = st.columns(2)
        values["altitude_m"] = left.number_input("Altitude (m)", min_value=0, max_value=9000, step=100, value=None,
                                                 key="altitude_m")
        values["group_size"] = right.number_input("Group size", min_value=1, max_value=100, step=1, value=None,
                                                  key="group_size")
        values["time"] = st.text_input("Local time (optional)", placeholder="HH:MM", key="time",
                                       help="Leave empty to use this laptop's clock.")
        if values["time"].strip() and typed_time(values["time"]) is None:
            st.warning("Write the time as HH:MM, like 16:05. Until then the laptop's clock is used.")
        st.caption(f"The date, and the time unless you type one, come from this laptop's clock "
                   f"({datetime.now():%Y-%m-%d %H:%M}) when you send a message. Set it to the trip's local time.")
    return from_form(values)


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
        with st.expander(card["title"], expanded=False):  # all cards start collapsed; tap a title to open it
            st.markdown(render.card_markdown(card, render.call_number(contacts), heading=False))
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
