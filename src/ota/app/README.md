# The app screen (Nixon)

A phone-width chat that runs on a laptop with Wi-Fi off. Your task is T3 in the team plan, due Mon 2 Nov; T4 is the Wi-Fi-off test on Fri 6 Nov.

From the repo folder, with Ollama running and the model created (`ollama create ota-qwen35-q8 -f models/Modelfile.qwen35.q8_0`; Qwen3.5-2B ships since 6 Nov, project log row 159):

```powershell
streamlit run src/ota/app/ui.py
```

The first load takes about a minute (the model, the triage classifier, the search index); after that each answer takes about 20 to 45 s on the laptop. Without Ollama or the model, `$env:OTA_ASSISTANT = "demo"` first runs the old example answers instead.

## What is here

| File | What it does |
|---|---|
| `ui.py` | The screen: offline badge, Emergency button and cards, trip details form, the chat |
| `gps.py` | **Built by Darren (F9; docs/HANDOVER.md section 7):** the GPS button's offline logic (country, nearest picker place, the form's fields), tested by `tests/test_gps.py`; checked on the phone on 11 Nov (project log row 182) |
| `assistant.py` | The assistant behind the chat (Joshua): the safety layer, then the model with its tools. Settings: `OTA_ASSISTANT` (`model` or `demo`), `OTA_VARIANT` (default `e1-sft-qwen35-2b-q8`, a row of `configs/eval_models.yaml`; `e1-sft-3ep-q8` is the Qwen3-1.7B model that shipped until 6 Nov), `OTA_ROUTER` (default `models/router/20261104_router_4089ec`), `OTA_ENGINE` (`langgraph`, the default since 12 Nov, or `loop`), `OTA_TOOLS` (`mcp`, the default since 12 Nov, or `direct`). LangGraph with MCP gives the loop's answers word for word (project log rows 185, 186); `OTA_ENGINE=loop` with `OTA_TOOLS=direct` is the set-up the evaluation runs used |
| `render.py` | Turns an answer into Markdown (numbered steps, warnings, casualty report, sources), the instant line and the no-answer message, and an emergency card into the Appendix B3 layout |
| `card_finder.py` | Which emergency card fits a message (phrases per card), so the pop-up opens it first (row 130) |
| `trip.py` | The trip profile from the form (`from_form`), with the laptop's date and time added when a message is sent (`with_clock`). Not `profile.py`: Streamlit puts this folder first on the import path, and a file named like one of Python's own modules replaces it (DEBUG_LOG, 4 Nov) |
| `sources.py` | Each cited chunk_id's title and section, read from the pieces file the search uses (`data/processed/chunks_400.jsonl`); without that file, the bare ids are shown |
| `demo.py` | The stand-in assistant the screen was built on: real IFRC steps for the demo scenarios, keyword triage. The tests still run on it (`OTA_ASSISTANT=demo`) |
| `hints.py` | The app's note under a calm answer (row 187): which figures a water, heat or cold question needs, or, under a "not covered" answer, where to go instead. It never changes the answer and never shows under a serious one |
| `../../../.streamlit/config.toml` | Usage statistics off, so the app makes no network calls |

## What a message does (project log row 128)

1. **At once (about 20 ms):** the red-flag rules and the triage classifier label the message. For EMERGENCY or URGENT, the Emergency pop-up opens by itself over the screen: the label, the number to call for the trip's country in large type (without one, the first number of all three countries, "Malaysia 999 · Nepal 102 (ambulance) · Japan 119 (fire and ambulance)"; the cards do the same), and the nine emergency cards (Not breathing (CPR) first, then Darren's eight), one box per card, showing only its title until tapped. The card for the current problem (`card_finder.py`, a short list of phrases per card, matched in the message and the sources its answer cites; rows 130, 133) moves to the top already open. A message that names no problem ("what do I do now?") keeps the last problem's card; with none at all, every card stays collapsed. Its ✕, or a tap outside it, closes it without restarting the page, so the answer carries on behind it; the label and number stay in the chat as a red box. The 🚨 Emergency button opens the same pop-up at any time, but pressing it while an answer is being written stops that answer (Streamlit restarts the page on a button).
2. **While the model writes:** a progress line says what it is doing ("Searching the manuals: …").
3. **The answer:** label, numbered steps, warnings and sources; under an EMERGENCY or URGENT answer, a button that opens the pop-up with that answer's cards first ("Open the full steps: Not Breathing (CPR)", or "Open the emergency cards" when none fits). It stays with its answer, but tapping any button while a new answer is being written stops that answer. The safety layer (`ota.guardrails.safety`, the one E7 measures) raises the label if the model said less, and puts "Call <number> now." first if the model left the number out.
4. **If the model fails** (Ollama not running, an answer out of format), the label, the number and a pointer to the cards stay on screen, with what went wrong.
5. **A serious chat stays serious** (project log row 129). Each message reaches the model alone, so a follow-up like "how do I do chest compressions" would read as ROUTINE. Once a message in the chat was EMERGENCY or URGENT (by the router or the model's answer), later ones keep at least that label: the pop-up opens again and the number goes first. **Start a new chat** (under the messages) clears the messages and the serious state once everyone is safe; the trip details stay.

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

Set the phone up this way first, or answers take too long (project log row 121). `scripts/phone.sh` does all of the Termux part in short commands (`ota start` for the shipped app, LangGraph with MCP; `ota start loop` for the loop with direct tools; `ota app MODE` between runs; `ota stop`, `ota pull`; the alias line is at the top of the script):

- **Termux and Chrome side by side in split screen** (Recents, tap the Termux icon, "Open in split screen view", then pick Chrome). With Chrome alone on screen, Android moves the hidden Termux onto slower cores and demo 1 took 150 s; side by side it took 64 s.
- **In Termux, run `export HF_HUB_OFFLINE=1` before starting Ollama and the app.** Without it, the search spends about 20 s trying to reach Hugging Face before it uses its saved copy. A new Termux session needs the rest of the settings too, in one line: `export PYTHONPATH=~/OTA/src OTA_EMBEDDER=plain HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 LD_PRELOAD="$PREFIX/lib/libpython3.14.so:$LD_PRELOAD"`.
- **Start Ollama with `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 ollama serve > ~/ollama.log 2>&1 &`.** Without the limit, Ollama keeps each model loaded beside the last, and Termux closed while loading a third (DEBUG_LOG, 4 Nov). `OLLAMA_KEEP_ALIVE=-1` keeps the model loaded between messages; Ollama's default unloads it after 5 minutes, and the next answer then waits for it to load again.
- **The model the app asks for is `ota-qwen35-q8`** (Qwen3.5-2B, project log row 159): create it once from the phone Modelfile, with the GGUF in the same folder (`ollama create ota-qwen35-q8 -f Modelfile.qwen35.q8_0.phone`). Its tokenizer, `Qwen/Qwen3.5-2B`, must be in the phone's Hugging Face cache. The triage classifier must be at `models/router/20261104_router_4089ec` in the repo folder, or set `OTA_ROUTER` to where it is.
- **Start the app from the repo folder with `streamlit run src/ota/app/ui.py --server.headless true`**, then open `http://localhost:8501` in Chrome on the other half of the screen. Wait for the first load (the model, the classifier and the index) before the recording starts.
