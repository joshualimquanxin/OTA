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

1. **Trip details form:** a "Trip details" expander with country, place, terrain (the training data's four, or type your own), altitude, group size and an optional local time. The place picker (`places.py`) lists common trekking places in the chosen country with approximate coordinates; "somewhere else" takes a typed name, latitude and longitude (both or neither). A typed time (`HH:MM`) goes in the profile, so `with_clock` keeps it; otherwise the laptop's clock is used. Each field keeps its value in `st.session_state`.
2. **A big red Emergency button** at the top. It shows the number to call first in large type, the country's other numbers, and the emergency cards, and works without the assistant. `ui.CARDS` holds `demo.EXAMPLE_CARD` until Darren's eight land (Drive folder, "emergency cards").
3. **Sources under each answer** by title and section (`sources.lookup`), each listed once.
4. **The casualty report** in a code block as plain lines, with the SMS line first when the answer carries the tool's `text`. The copy button shows all the time (a phone has no hover) above the text, and the box wraps at phone width instead of scrolling sideways.
5. **An "offline" badge** under the title.

The place coordinates are approximate and not from a DATA_CARD source: check them on a map before the demo.

Check it without a browser as you go:

```powershell
pytest tests/test_app.py
```

## T4: the Wi-Fi-off test (Fri 6 Nov)

On Joshua's phone, turn on flight mode (Wi-Fi and mobile data off), run the app through the three demo scenarios, record it with the phone's screen recorder and upload the recording to the Drive folder's `recordings` subfolder. If the phone fails on the day, run the same test on the laptop (Windows: Snipping Tool, then Record; Mac: Cmd+Shift+5).

Set the phone up this way first, or answers take too long (project log row 121):

- **Termux and Chrome side by side in split screen** (Recents, tap the Termux icon, "Open in split screen view", then pick Chrome). With Chrome alone on screen, Android moves the hidden Termux onto slower cores and demo 1 took 150 s; side by side it took 64 s.
- **In Termux, run `export HF_HUB_OFFLINE=1` before starting Ollama and the app.** Without it, the search spends about 20 s trying to reach Hugging Face before it uses its saved copy. A new Termux session needs the rest of the settings too, in one line: `export PYTHONPATH=~/OTA/src OTA_EMBEDDER=plain HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 LD_PRELOAD="$PREFIX/lib/libpython3.14.so:$LD_PRELOAD"`.
- **Start Ollama with `OLLAMA_MAX_LOADED_MODELS=1 ollama serve > ~/ollama.log 2>&1 &`.** Without the limit, Ollama keeps each model loaded beside the last, and Termux closed while loading a third (DEBUG_LOG, 4 Nov).
