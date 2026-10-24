# The app screen (Nixon)

A phone-width chat that runs on a laptop with Wi-Fi off. Your task is T3 in the team plan, due Mon 2 Nov; T4 is the Wi-Fi-off test on Fri 6 Nov.

```powershell
streamlit run src/ota/app/ui.py
```

## What is here

| File | What it does |
|---|---|
| `ui.py` | The screen: a country picker, the chat, and the comments marked `T3 (Nixon)` where your five items go |
| `render.py` | Turns an answer into Markdown (numbered steps, warnings, casualty report, sources) and an emergency card into the Appendix B3 layout |
| `demo.py` | A stand-in assistant with the real assistant's signature: real IFRC steps for the demo scenarios, keyword triage, one example card |
| `../../../.streamlit/config.toml` | Usage statistics off, so the app makes no network calls |

The chat already works: type one of the three demo scenarios (team plan, Appendix A) and you get numbered steps and "Do NOT" warnings. When Joshua's assistant is ready, one import line in `ui.py` changes and the screen stays the same.

## T3: the five items (Mon 2 Nov)

Each has a `# T3 (Nixon)` comment in `ui.py` where it goes:

1. **Trip details form:** country, terrain, altitude, group size (the trip profile in docs/INTERFACES.md). Keep it in `st.session_state`; `st.form` or the sidebar both work. The country picker that is there now is the placeholder.
2. **A big red Emergency button** (`st.button(..., type="primary")`) that shows the emergency cards straight away, with the local number from `emergency_contacts`. `render.card_markdown` draws a card; `demo.EXAMPLE_CARD` is one card until Darren's eight land (Drive folder, "emergency cards").
3. **Sources under each answer:** the answer's `citations` are chunk ids; show each piece's title and section instead (the search results carry them).
4. **A copy button for the casualty report:** `render.answer_markdown` already puts it in a code block, which Streamlit gives a copy button; check it looks right on a phone-width screen.
5. **An "offline" badge** (`st.badge` or a coloured caption) that says no network is used.

Check it without a browser as you go:

```powershell
pytest tests/test_app.py
```

## T4: the Wi-Fi-off test (Fri 6 Nov)

Turn Wi-Fi off, run the app through the three demo scenarios, screen-record it (Windows: Snipping Tool, then Record; Mac: Cmd+Shift+5) and upload the recording to the Drive folder's `recordings` subfolder.
