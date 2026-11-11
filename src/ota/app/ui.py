"""The app screen (team plan T3, Nixon): a phone-width chat that runs with Wi-Fi off.

    streamlit run src/ota/app/ui.py

Every message goes through the assistant in ``assistant.py`` (Joshua): the model on Ollama with its
tools, behind the safety layer E7 measures. ``OTA_ASSISTANT=demo`` runs ``demo.py``'s example answers
instead, with no model. From the top: the offline badge, the Emergency button (its cards work without
the assistant), the trip details form, then the chat, with each answer's sources by title and section
and the casualty report in a box with a copy button.

A serious message gets its label and the number to call at once, from the red-flag rules and the
classifier, with the emergency cards under it, while the model writes the steps; a progress line says
what it is doing. If the model can't answer, the number and the cards stay.
"""

from __future__ import annotations

import os
import pathlib
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

from ota.app import assistant as assistant_module
from ota.app import card_finder, gps, hints, places, render, sources
from ota.app.trip import from_form, typed_time, with_clock
from ota.guardrails import safety
from ota.guardrails.cards import CARDS as _REAL_CARDS
from ota.tools.emergency import CONTACTS, emergency_contacts

# GPS button component (F9, Darren).  declare_component points to the index.html
# in gps_component/.  Streamlit renders it in an iframe that can postMessage back
# to Python, so no URL navigation or new package is needed.
_GPS_COMPONENT = components.declare_component(
    "gps_button",
    path=str(pathlib.Path(__file__).parent / "gps_component"),
)

# Phone width; a big red Emergency button; code blocks (the casualty report) wrap instead of scrolling
# sideways, and their copy button shows all the time (a phone has no hover) in a row of its own above the text.
CSS = """<style>
.block-container {max-width: 430px; padding-top: 1rem;}
h1 {font-size: 2rem !important; padding: 0 0 0.25rem 0 !important;}
[data-testid="stChatMessage"] ol {padding-left: 1.3rem;}
[data-testid="stChatMessage"] li {margin: 0.45rem 0; line-height: 1.5;}
[data-testid="stChatMessage"] ol li::marker {font-weight: 700; color: #c62828;}
[data-testid="stDialog"] h3 {font-size: 1.7rem; line-height: 1.25;}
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
CARDS = _REAL_CARDS  # Not breathing (CPR) and Darren's eight (F5), src/ota/guardrails/cards.py


def trip_profile() -> dict:
    """The trip details form (docs/INTERFACES.md, "Trip profile"). Each field keeps its value in
    st.session_state under its key, so the form stays filled in between messages. The place picker
    gives the region and its coordinates; "somewhere else" lets the person type them."""
    values = {}
    with st.expander("Trip details", expanded=False):
        # GPS button (F9, Darren).  _GPS_COMPONENT renders gps_component/index.html in
        # an iframe; when the user grants location the JS calls
        # Streamlit.setComponentValue({lat, lon}), which triggers a rerun and delivers
        # the dict here as `gps_result` — no URL navigation needed.
        gps_result = _GPS_COMPONENT(key="gps_btn")
        if isinstance(gps_result, dict) and "lat" in gps_result:
            _last = st.session_state.get("_gps_last")
            _cur = (gps_result["lat"], gps_result["lon"])
            if _last != _cur:  # only act when a genuinely new fix arrives
                st.session_state["_gps_last"] = _cur
                try:
                    plat, plon = float(gps_result["lat"]), float(gps_result["lon"])
                    fvals = gps.form_values(plat, plon)
                    if fvals.get("country"):
                        st.session_state["country"] = fvals["country"]
                    if fvals.get("place"):
                        st.session_state["place"] = fvals["place"]
                    elif fvals.get("lat") is not None:
                        # Country/place not recognised (unsupported region): fall back to
                        # "somewhere else" so the lat/lon number inputs appear pre-filled.
                        st.session_state["place"] = places.OTHER
                    if fvals.get("lat") is not None:
                        st.session_state["lat"] = fvals["lat"]
                    if fvals.get("lon") is not None:
                        st.session_state["lon"] = fvals["lon"]
                    st.caption(f"📍 GPS fix applied: lat {plat:.4f}, lon {plon:.4f}")
                    st.toast("📍 Location locked — trip details filled automatically!", icon="✅")
                except (ValueError, TypeError):
                    pass
        # Fallback: query-param path kept for the automated tests (test_gps.py).
        query_lat = st.query_params.get("gps_lat")
        query_lon = st.query_params.get("gps_lon")
        if query_lat and query_lon:
            try:
                plat, plon = float(query_lat), float(query_lon)
                fvals = gps.form_values(plat, plon)
                if fvals.get("country"):
                    st.session_state["country"] = fvals["country"]
                if fvals.get("place"):
                    st.session_state["place"] = fvals["place"]
                if fvals.get("lat") is not None:
                    st.session_state["lat"] = fvals["lat"]
                if fvals.get("lon") is not None:
                    st.session_state["lon"] = fvals["lon"]
                st.caption(f"📍 GPS fix applied: lat {plat:.4f}, lon {plon:.4f}")
            except (ValueError, TypeError):
                pass
            st.query_params.clear()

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
                                       help="Leave empty to use this device's clock.")
        if values["time"].strip() and typed_time(values["time"]) is None:
            st.warning("Write the time as HH:MM, like 16:05. Until then the laptop's clock is used.")
        st.caption(f"The date, and the time unless you type one, come from this device's clock "
                   f"({datetime.now():%Y-%m-%d %H:%M}) when you send a message. Set it to the trip's local time.")
    return from_form(values)


@st.dialog("🚨 Emergency", on_dismiss="ignore")
def emergency_panel(code: str | None, label: str | None = None, carried: bool = False,
                    open_titles: tuple[str, ...] = ()) -> None:
    """The numbers for the trip's country and the emergency cards, in a pop-up over the screen wherever it is
    scrolled to. Its ✕ (or a tap outside it) closes it without restarting the page, so an answer being written
    behind it carries on. ``label`` is the router's, when a serious message opened it, and ``carried`` says the
    label was kept from earlier in the chat. The cards in ``open_titles`` (the ones the chat's messages fit,
    ``card_finder``) come first and open; the rest stay collapsed below. None of it needs the assistant, so it
    works even if the model doesn't."""
    contacts = emergency_contacts(code) if code else {"error": "no country"}
    if label:
        st.markdown(f"**{render.BADGES.get(label, label)}** · the steps are being written behind this; ✕ to see them")
        if carried:
            st.caption(CARRIED_NOTE)
    st.error(render.numbers_markdown(contacts))
    lat, lon = st.session_state.get("lat"), st.session_state.get("lon")
    if lat is not None and lon is not None:
        st.caption(f"📍 GPS position for rescuers: **{lat:.4f}, {lon:.4f}**")
    st.caption("Tap a card to open it")
    first = [card for card in CARDS if card["title"] in open_titles]
    for card in first + [card for card in CARDS if card not in first]:
        with st.expander(card["title"], expanded=card in first):
            st.markdown(render.card_markdown(card, render.call_number(contacts), heading=False))


def emergency(code: str | None) -> None:
    """The Emergency button: it opens the pop-up."""
    if st.button("🚨 Emergency", type="primary", width="stretch"):
        emergency_panel(code, open_titles=tuple(st.session_state.get("cards", [])))


@st.cache_resource(show_spinner="Loading the model, the triage classifier and the manuals (about a minute the first time)…")
def get_assistant(mode: str):
    """Built once per app start and shared by every message. A failure isn't kept, so the next message tries again."""
    return assistant_module.load(mode)


def step_label(name: str, arguments: dict) -> str:
    """The progress line for a tool call as it starts."""
    if name == "search_manuals":
        return f"Searching the manuals: {arguments.get('query', '')}"
    if name == "emergency_contacts":
        return "Looking up the emergency numbers"
    return f"Using the {name} tool"


CARRIED_NOTE = "Kept from earlier in this chat. Tap “Start a new chat” at the bottom once everyone is safe."


def serious_router(router: safety.Route, text: str) -> safety.Route:
    """The router's label, kept at least as serious as anything earlier in this chat (project log row 129),
    and the chat's serious state raised to it. The state is set before the model runs, so it holds even if
    the answer is cut off."""
    router = safety.carry(router, st.session_state.get("serious"))
    mark_serious(router.label, text)
    return router


def mark_serious(label: str | None, text: str = "") -> None:
    """Raise the chat's serious state to ``label`` if it is EMERGENCY or URGENT, and make the cards ``text`` fits the
    chat's cards: the current problem's only (row 133). A message that fits none ("what do I do now?") keeps the
    last problem's, so a follow-up doesn't lose its card."""
    if label in safety.RED:
        st.session_state.serious = safety.more_serious(st.session_state.get("serious"), label)
        found = card_finder.matching(text)
        if found:
            st.session_state.cards = found


def new_chat() -> None:
    """The "Start a new chat" button: the messages and the serious state go, the trip details stay."""
    st.session_state.messages = []
    st.session_state.pop("serious", None)
    st.session_state.pop("cards", None)


def instant(router: safety.Route, code: str | None) -> None:
    """For a serious message, before the model starts: the Emergency pop-up opens by itself, and the label and
    the number to call stay in the chat once it is closed."""
    if not router.red:
        return
    st.error(render.first_check_markdown(router.label, safety.call_line(code)))
    if router.carried:
        st.caption(CARRIED_NOTE)
    emergency_panel(code, router.label, router.carried, tuple(st.session_state.get("cards", [])))


BOXES = {"🔴": st.error, "🟠": st.warning, "🟢": st.success, "🔵": st.info}  # one coloured box per label (render.BADGES)


def show(markdown: str) -> None:
    """An answer, or what stays when there is none, as it is kept in the chat (the Markdown is unchanged).
    Its first line, the label and the evacuation reason, goes in a box coloured by the label, the steps and warnings
    follow as text, and the sources, which come last, in small type. A text without a label is shown as it is."""
    first, _, rest = markdown.partition("\n")
    box = next((draw for badge, draw in BOXES.items() if first.startswith(f"**{badge}")), None)
    if box is None:
        st.markdown(markdown)
        return
    box(first)
    body, marker, sources_text = rest.partition("\n**Sources**")
    if body.strip():
        st.markdown(body)
    if marker:
        st.caption("**Sources**" + sources_text)


def answer_message(helper, text: str, profile: dict) -> tuple[str, list[str] | None]:
    """Show the assistant's reply as it comes, and return the Markdown kept in the chat history with the cards
    its button opens: None for an answer that isn't serious, which gets no button."""
    router = serious_router(helper.route(text), text)
    code = safety.country_for(text, profile)
    instant(router, code)
    ran: list[str] = []  # the tools that ran, for the note under the answer

    def on_step(name: str, arguments: dict) -> None:
        ran.append(name)
        status.update(label=step_label(name, arguments))

    with st.status("Writing the answer: about 45 s on the phone…", expanded=False) as status:
        reply = helper.reply(text, with_clock(profile), router, on_step=on_step)  # the device's date and time go in the Trip details line
        status.update(label=f"Answered in {reply.seconds:.0f} s" if reply.answer else f"No answer after {reply.seconds:.0f} s",
                      state="complete" if reply.answer else "error")
    if reply.answer is None:
        shown = render.failure_markdown(router.label if router.red else None, safety.call_line(code), reply.problem)
        return shown, (chat_cards() if router.red else None)
    cited = sources.lookup(reply.answer["citations"], helper.pieces_path)
    sections = " ".join(cited[c]["section"] if c in cited else c for c in reply.answer["citations"])
    mark_serious(reply.answer["triage"], f"{text}\n{sections}")  # the model can find it serious when the router didn't;
    serious = router.red or reply.answer["triage"] in safety.RED  # the cited sections find a card despite typos
    note = hints.note(text, reply.answer, ran, serious)  # the app's note, not the model's: the answer is unchanged
    shown = render.answer_markdown(reply.answer, cited, note)
    return shown, (chat_cards() if reply.answer["triage"] in safety.RED else None)


def chat_cards() -> list[str]:
    """The cards that fit this chat so far (``card_finder``), as a list kept with an answer."""
    return list(st.session_state.get("cards", []))


def cards_button(index: int, cards: list[str] | None, code: str | None) -> None:
    """Under a serious answer, the button that opens the Emergency pop-up with that answer's cards open first (row 130)."""
    if cards is None:
        return
    if st.button(render.cards_button_label(cards), key=f"cards-{index}", icon=":material/menu_book:", width="stretch"):
        emergency_panel(code, open_titles=tuple(cards))


def main() -> None:
    st.set_page_config(page_title="OTA", page_icon="⛑️", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("OTA")
    st.badge("Offline: no network used", icon=":material/wifi_off:", color="green")
    try:
        helper, load_problem = get_assistant(os.environ.get("OTA_ASSISTANT", "model")), None
    except Exception as error:  # noqa: BLE001 - shown on the screen; the Emergency button still works
        helper, load_problem = None, f"{type(error).__name__}: {error}"
    if helper is None:
        st.error(f"The assistant didn't load ({load_problem}). The Emergency button and its cards still work.")
    else:
        st.caption(f"Offline Trail Assistant · {helper.label}")

    top = st.container()  # the Emergency button goes above the form, but needs the form's country
    profile = trip_profile()
    with top:
        emergency(profile.get("country"))

    if "messages" not in st.session_state:
        st.session_state.messages = []
    code = profile.get("country")
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":  # an if, not a one-line "x if c else y": Streamlit prints those (row 187)
                show(message["content"])
            else:
                st.markdown(message["content"])
            cards_button(index, message.get("cards"), code)

    text = st.chat_input("What's happening?")
    if text:
        st.session_state.messages.append({"role": "user", "content": text})
        with st.chat_message("user"):
            st.markdown(text)
        with st.chat_message("assistant"):
            if helper is None:
                router = serious_router(safety.route(text, "rules"), text)
                instant(router, safety.country_for(text, profile))
                shown = render.failure_markdown(router.label, safety.call_line(safety.country_for(text, profile)),
                                                f"the assistant didn't load: {load_problem}")
                cards = chat_cards() if router.red else None
            else:
                shown, cards = answer_message(helper, text, profile)
            show(shown)
            cards_button(len(st.session_state.messages), cards, code)
        st.session_state.messages.append({"role": "assistant", "content": shown, "cards": cards})

    if not st.session_state.messages:
        st.caption("Describe what is happening: who is hurt, what happened, and where you are. "
                   "For example: “Snake bit my ankle, Malaysia, 2 hours from the trailhead.”")

    if st.session_state.messages:
        serious = st.session_state.get("serious")
        if serious:
            st.caption(f"This chat is treated as {render.BADGES[serious]} until you start a new one. "
                       "Do that once everyone is safe.")
        st.button("Start a new chat", icon=":material/restart_alt:", width="stretch", on_click=new_chat,
                  help="Clears the messages and the serious state; the trip details stay.")


main()
