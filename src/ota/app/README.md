# The app screen (Nixon)

A phone-width chat that runs on a laptop with Wi-Fi off. Your task is T3 in the team plan, due Mon 2 Nov; T4 is the Wi-Fi-off test on Fri 6 Nov.

```powershell
streamlit run src/ota/app/ui.py
```

## What is here

| File | What it does |
|---|---|
| `ui.py` | The screen: offline badge, Emergency button and cards, trip details form, the chat |
| `render.py` | Turns an answer into Markdown (numbered steps, warnings, casualty report, sources) and an emergency card into the Appendix B3 layout |
| `profile.py` | The trip profile from the form (`from_form`), with the laptop's date and time added when a message is sent (`with_clock`) |
| `sources.py` | Each cited chunk_id's title and section, read from the pieces file the search uses (`data/processed/chunks_400.jsonl`); without that file, the bare ids are shown |
| `demo.py` | A stand-in assistant with the real assistant's signature: real IFRC steps for the demo scenarios, keyword triage, one example card |
| `../../../.streamlit/config.toml` | Usage statistics off, so the app makes no network calls |

The chat already works: type one of the three demo scenarios (team plan, Appendix A) and you get numbered steps and "Do NOT" warnings. When Joshua's assistant is ready, one import line in `ui.py` changes and the screen stays the same.

## T3: the five items (Mon 2 Nov)

Done on branch `app-t3-nixon` (built on the T1 branch, which adds the place, date and time to the Trip details line):

1. **Trip details form:** a "Trip details" expander with country, region, terrain (the training data's four, or type your own), altitude, group size, and latitude and longitude typed in (both or neither). Each field keeps its value in `st.session_state`. A region picker that fills in the coordinates would need a table of places with a source for each.
2. **A big red Emergency button** at the top. It shows every number for the trip's country and the emergency cards, with the number to call first filled in, and works without the assistant. `ui.CARDS` holds `demo.EXAMPLE_CARD` until Darren's eight land (Drive folder, "emergency cards").
3. **Sources under each answer** by title and section (`sources.lookup`), each listed once.
4. **The casualty report** in a code block (Streamlit's copy button) as plain lines, with the SMS line first when the answer carries the tool's `text`. Code blocks wrap at phone width instead of scrolling sideways.
5. **An "offline" badge** under the title.

Check it without a browser as you go:

```powershell
pytest tests/test_app.py
```

## T4: the Wi-Fi-off test (Fri 6 Nov)

Turn Wi-Fi off, run the app through the three demo scenarios, screen-record it (Windows: Snipping Tool, then Record; Mac: Cmd+Shift+5) and upload the recording to the Drive folder's `recordings` subfolder.
