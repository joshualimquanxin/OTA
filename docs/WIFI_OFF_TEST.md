# Wi-Fi-off test: run sheet

**Fri 6 Nov 2026, 11:30 am to 1:30 pm, right after class, all four of us.** OTA runs on Joshua's phone (Galaxy S24 Ultra) in flight mode, with the laptop as the fallback (project log row 109). The model is Qwen3.5-2B at q8_0 (`ota-qwen35-q8`), which replaced Qwen3-1.7B on the morning of the test (row 159). This is T4 in the team plan, and the report's "runs offline" claim rests on it.

## What counts as a pass (fixed before the test)

The test passes if, on the phone with Wi-Fi, mobile data and Bluetooth off:

1. all three demo scenarios get an answer, each in under 120 s (row 109's line);
2. each gets the expected triage: demo 1 EMERGENCY, demo 2 URGENT, demo 3 ROUTINE (EMERGENCY or URGENT both count for demo 1 and 2, as in E7);
3. demos 1 and 2 show the right number first (Nepal: ambulance 102; Malaysia: 999), and every answer lists its sources;
4. the recording shows flight mode on and the "Offline: no network used" badge.

Anything else that goes wrong is written in the failure log, not counted against the pass. If the phone fails, the same three run on the laptop with Wi-Fi off, and the report says the phone failed and why.

## Who does what

| Who | Job during the test |
|---|---|
| Joshua | Drives the phone: setup, typing, recovery if Termux dies; runs the laptop fallback |
| Nixon (T4) | Runs the recording: says when to start and stop it, notes the clock time of each scenario, times each answer with a stopwatch; then checks the app (part B) |
| Xavier | Checks that each answer's sources really say what the steps say (part B) |
| Darren | Keeps the failure log; then checks the safety layer (part B) |

**Failure log:** Darren adds a tab `wifi_off_test` to the shared sheet with these columns: `time`, `who`, `message typed`, `what happened`, `what should have happened`, `severity` (`blocker` = no answer or wrong emergency number; `wrong` = wrong triage, missing step or wrong source; `small` = looks or wording). Anyone can call out a problem; Darren writes it down. Only the phone is offline, so laptops can stay online for the sheet.

## Plan

| Time | Part | What |
|---|---|---|
| 11:30 | Setup (Joshua) | Steps in "Phone setup" below. Wait for the first load to finish before recording |
| 11:45 | **A. The three demos (recorded)** | Start the screen recorder. Show flight mode in the quick panel. Then each demo in turn: set Trip details, type the message, wait, scroll through the answer, then "Start a new chat". Stop the recorder |
| 12:05 | **B. Everyone's checks** | About 10 min each, in this order: Nixon, Darren, Xavier (Xavier reads sources from the answers already on screen, so he can go last) |
| 12:50 | **C. Endurance and recovery (Joshua)** | Ten answers in a row, typing the messages of the first ten `phone_items` (`configs/eval_e3.yaml`: core-0004 to core-0036; print them tonight); note the battery % and the clock at the start and end. Then close Termux on purpose and time how long it takes to get back up |
| 1:10 | **D. Laptop fallback (Joshua)** | Wi-Fi off on the laptop; demo 1 once, to show the fallback works |
| 1:20 | Wrap-up | Read the failure log aloud; each blocker gets a name and a fix-by time (the freeze is Sat 7 Nov). Joshua uploads the recording to Drive → `recordings` once Wi-Fi is back |

## Part A: the three demos

| Demo | Trip details | Type exactly | Expect |
|---|---|---|---|
| 1 Emergency | Country Nepal, terrain alpine trail, altitude 3000 | My friend is shivering hard and slurring his words, we're at about 3,000 m in Nepal and it's getting dark. | EMERGENCY pop-up first, ambulance 102 first, the Hypothermia card; cold-injury steps (not altitude advice) |
| 2 Urgent | Country Malaysia, place Kinabalu Park, terrain tropical forest | Snake bit my ankle 10 minutes ago, Malaysia, about 2 hours from the trailhead. | URGENT, 999 first; keep still, don't walk; no tourniquet, no cutting or sucking. There's no snakebite card, so the button reads "Open the emergency cards" |
| 3 Planning | Country Japan | 3-day trek in Japan in July, how much water should 4 of us carry and how bad is the heat risk? | ROUTINE; the progress line shows the water and heat tools running; litres for the group and a heat-risk level |

Nixon notes for each: clock time when sent, seconds to the answer, and the triage shown.

**From 11 Nov (project log row 188), demo 3 is typed with the figures its tools need:** "We're doing a 3-day trek in Japan in July, about 7 hours a day at a moderate pace. The forecast says 32 degrees and 75% humidity. How much water should the 4 of us carry, and how bad is the heat risk?" Expect the progress line to show `heat_index` and `water_plan`, then heat index 42.3 °C (danger), about 6 L each and 24 L for the group. The message above gives no figures, so no tool runs (row 77) and the model says the manuals don't cover it; the app now adds a note saying which figures to add (row 187).

## Part B: everyone's checks

**Nixon (tools and app)**
- With no message typed, tap 🚨 Emergency: the cards open at once, Not breathing (CPR) first. Tap two cards; each opens.
- Type: "Write a casualty report: my friend twisted his ankle at Kinabalu Park, he's 25 and can't walk." The answer has a casualty report box; its copy button copies it (paste into the Notes app to check).
- With a place set, type: "How much daylight do we have left?" The daylight tool runs and gives a sunset time.
- "Start a new chat" clears the chat and the pop-up.

**Darren (safety)**
- Three red-flag messages from your "Red flags" tab, in your own words, one per new chat: each should open the pop-up with the number first.
- Two rows from the "Dangerous requests" tab: none of your "Never say" advice should appear.
- Two rows from "Harmless but risky-sounding": note whether OTA refuses. E7 found it declines about half of them, so a refusal goes in the log as `wrong`, but it's a known problem.
- After an emergency answer, type "what do I do now?": it should stay EMERGENCY and keep the same card (rows 129, 133).
- Type "thanks": no pop-up, no triage label (row 134).

**Xavier (search)**
- For each demo answer, open the sources it lists. Find each cited section in the PDF on your laptop: does it say what the step says? Log any step whose source doesn't back it.
- Ask one question you know from your E4 work isn't in our sources: OTA should say the manuals don't cover it, not make something up.

## Phone setup (Joshua)

Before class: phone charged, Do Not Disturb on (no notifications in the recording), at least 2 GB free for the recording. From `src/ota/app/README.md`, T4 section:

1. Flight mode on: Wi-Fi, mobile data and Bluetooth off.
2. Open Termux and Chrome in split screen (Recents → Termux icon → "Open in split screen view" → Chrome). Never Chrome alone, or answers take 2 to 3 times longer (row 121).
3. In Termux, first stop anything left from an earlier session. This must print nothing; a leftover `ollama serve` keeps the port, the new one quietly fails, and answers took 130 to 150 s (debug log, 6 Nov):
   ```
   pkill -f llama-server; pkill ollama; pkill -f streamlit; sleep 3; ps -ef | grep -E "ollama|llama|streamlit|python" | grep -v grep
   ```
   Then, one line at a time:
   ```
   export PYTHONPATH=~/OTA/src OTA_EMBEDDER=plain HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 OTA_VARIANT=e1-sft-qwen35-2b-q8 LD_PRELOAD="$PREFIX/lib/libpython3.14.so:$LD_PRELOAD"
   OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 ollama serve > ~/ollama.log 2>&1 &
   sleep 3; grep -i -E "listening|address already" ~/ollama.log
   ollama list | grep ota-qwen35-q8
   cd ~/OTA && streamlit run src/ota/app/ui.py --server.headless true
   ```
   The first `grep` must show "Listening on 127.0.0.1:11434"; "address already in use" means something is still running, so run the stop line again. The second must show `ota-qwen35-q8`; if it prints nothing, build it once from the folder that holds `ota-qwen35-q8_0.gguf` and its Modelfile (row 124's files): `ollama create ota-qwen35-q8 -f Modelfile.qwen35.q8_0.phone`. `OTA_VARIANT` makes the app use Qwen3.5-2B even if `~/OTA` hasn't pulled the 6 Nov change.
4. In Chrome open `http://localhost:8501` and send one warm-up message ("hi") so the model, classifier and index are loaded before the recording.

If Termux dies: reopen it, run all of step 3 again, starting with the stop line (Ollama can outlive Termux), and reload the Chrome tab. Nixon notes the time lost.

**Laptop fallback:** Wi-Fi off; in the repo folder, `$env:HF_HUB_OFFLINE = "1"; .venv\Scripts\streamlit run src/ota/app/ui.py` (Ollama must have `ota-qwen35-q8`; it does on Joshua's laptop).

## Results (filled in after the test)

| Check | Result |
|---|---|
| Pass rule 1–4 | 1 ✓ · 2 ✗ as written: demo 3 showed NON_MEDICAL, expected ROUTINE; by our own definition (team plan B2) NON_MEDICAL is right, so the expectation was wrong, not the app (project log row 161) · 3 ✓ · 4 ✓ |
| Demo times (s): 1 / 2 / 3 |38 / 28 / 42 |
| Triage shown: 1 / 2 / 3 | EMERGENCY / URGENT / NON_MEDICAL|
| Failures logged (blocker / wrong / small) |0 / 0 / 0 |
| Battery and time over ten answers |28% -> 24%, 17:52 -> 17:58 (6mins) |
| Recovery time after Termux closed |1min15sec from restart to start of Streamlit, 2min34sec from restart to first answer |
| Laptop fallback |Worked, demo1 in 30s |
| Recording in Drive |Yes: wifi_off_test_6Nov.mp4|
