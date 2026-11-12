# From a blank device to the first answer

This page takes a Windows laptop or an Android phone with nothing on it to OTA answering a question with the internet off. You need the submission zip (`OTA_submission.zip`, about 2.3 GB; 2.4 GB unzipped) and internet for the setup only.

Do the **Laptop** part first. It is shorter and every step is a download or one pasted line. The **Phone** part is the system we present, but it takes longer and has steps we could not re-run from zero (see the next section).

## What these steps were run on

| | Laptop | Phone |
|---|---|---|
| Device | Windows 11 Pro laptop, no GPU used | Samsung Galaxy S24 Ultra |
| Runs in | PowerShell, a Python virtual environment | Termux v0.119.0-beta.3 (the GitHub build), screen in Chrome |
| Python | 3.12.10 | 3.14.8 |
| Ollama | 0.40.13 | 0.40.13 |
| Main packages | `requirements.txt` (torch 2.14.1, transformers 5.20.2) | `requirements-phone.txt` (torch 2.15.0, transformers 5.22.1) |

**What is confirmed and what is not.** Please read this before you start.

- **Laptop:** steps 6 to 14 are the commands this laptop runs OTA with, and a teammate set up a fresh copy of the repo with the README's version of them on 11 Nov (`docs/DEBUG_LOG.md`, 11 Nov). We have **not** run the steps on a factory-new Windows install, so steps 1 to 5 (the downloads) are written from the installers' own pages.
- **Phone:** the Termux packages (step 5) and the Python packages (`requirements-phone.txt`) are **a record of the working phone**: its own `apt-mark showmanual` and `pip freeze`. That phone was set up a few packages at a time from 3 Nov on. We have **not** run these steps in this order on a factory-new phone. The steps marked *(not re-run)* are the ones we could not check again. Everything from step 13 on (starting, checking, stopping) is what we do every time we run it.

## What is in the zip

Unzipped, it is one folder, `OTA`. It is the code as committed to git, plus the files git never holds:

| In the zip | What it is | Size |
|---|---|---|
| everything else | The code, tests, configs, test questions, result summaries and docs, exactly as in git | 4 MB |
| `models/ota-qwen35-q8_0.gguf` | The model: Qwen3.5-2B, fine-tuned by us, as one file for Ollama | 2.0 GB |
| `models/router/20261104_router_4089ec/` | The triage classifier (5 files) | 92 MB |
| `data/index/chunks_400__…-all-MiniLM-L6-v2.json` and `.npz` | The saved search index | 2.7 MB |
| `data/processed/chunks_400.jsonl` | The manuals, cut into 1,650 pieces the search looks through | 2.4 MB |
| `results/runs/` | 110 run folders: the saved answers the results were read from, up to 7 Nov | 308 MB |

Every file is already in its place. You do not move anything.

**Not in the zip:** the source PDFs. Some are copyrighted and not ours to hand on. `data/DATA_CARD.md` lists each one with its link and licence. The app does not need them: it searches the pieces file. No API key is in the zip either, and the app needs none.

---

## Part A: Laptop (Windows 10 or 11)

You need about 10 GB of free disk and about half an hour, mostly waiting for downloads. Both are our estimates: we have not timed a setup from zero.

### A1. Install and unpack

1. **Unpack the zip.** Right-click `OTA_submission.zip`, choose **Extract All…**, type `C:\` in the box and click **Extract**.
   *You should see* a folder `C:\OTA` with `README.md` inside it.
2. **Install Python 3.12.** Open <https://www.python.org/downloads/release/python-31210/>, scroll to **Files**, download **Windows installer (64-bit)** and run it. On its first screen tick **Add python.exe to PATH**, then click **Install Now**.
   *You should see* "Setup was successful".
3. **Install Ollama.** Open <https://ollama.com/download/windows>, click **Download for Windows** and run the installer.
   *You should see* a small llama icon near the clock (bottom right; it may be under the **^** arrow).
4. **Open PowerShell in the folder.** Press the Windows key, type `powershell`, press Enter. Then type this and press Enter:
   ```powershell
   cd C:\OTA
   ```
   *You should see* the line now start with `PS C:\OTA>`.
5. **Check the two installs.** Type:
   ```powershell
   py -3.12 --version; ollama --version
   ```
   *You should see* `Python 3.12.10` and `ollama version is` with a number (we ran 0.40.13; yours may be newer). If either is "not recognized", close PowerShell, open it again and repeat step 4.

Git is not needed with the zip. You only need it (<https://git-scm.com/download/win>) if you have access to the repository and clone it; then copy the big files from the zip into the same places.

### A2. Set up (one time, needs internet)

6. **Make a private Python environment.** Type:
   ```powershell
   py -3.12 -m venv .venv
   ```
   *You should see* nothing for a few seconds, then the prompt again. A folder `.venv` now exists.
7. **Install the packages.** Type:
   ```powershell
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   This is a large download (PyTorch among others) and takes several minutes.
   *You should see* a last line starting `Successfully installed`.
8. **Install OTA itself.** Type:
   ```powershell
   .venv\Scripts\python -m pip install -e .
   ```
   *You should see* `Successfully installed ota-0.1.0`.
9. **Give the model to Ollama.** Type:
   ```powershell
   ollama create ota-qwen35-q8 -f models/Modelfile.qwen35.q8_0
   ```
   *You should see* `success` after a minute or so. `ollama list` now has a line `ota-qwen35-q8`.
10. **The one online download.** The app needs two small things from Hugging Face: the model's tokenizer and the search embedder (about 110 MB). Type this as one line:
    ```powershell
    .venv\Scripts\python -c "from transformers import AutoTokenizer; from sentence_transformers import SentenceTransformer; AutoTokenizer.from_pretrained('Qwen/Qwen3.5-2B'); SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print('ready')"
    ```
    *You should see* `ready` on the last line. Warnings about "symlinks" are harmless.

From here on the laptop needs no internet. You can turn Wi-Fi off now to see that for yourself.

### A3. Start

11. **Start the app.** Type this as one line:
    ```powershell
    $env:HF_HUB_OFFLINE = "1"; .venv\Scripts\streamlit run src/ota/app/ui.py
    ```
    If it asks for an email, just press Enter.
    *You should see* `Local URL: http://localhost:8501`, and your browser opens a page titled **OTA** with a green badge "Offline: no network used".
12. **Wait for the first load.** The page takes about a minute to appear in full, while it loads the model, the classifier and the index.
    *You should see* a grey line under the title: "Offline Trail Assistant · …". A red box starting "The assistant didn't load" means a step above was missed: see "If something goes wrong".

### A4. Check that it works

13. Click **Trip details**, set **Country** to **Malaysia**, then type this in the box at the bottom ("What's happening?") and press Enter:

    > Snake bit my ankle 10 minutes ago, Malaysia, about 2 hours from the trailhead.

    Three things should happen:
    1. **At once:** a pop-up opens with the label **URGENT** and the number **999** in large type.
    2. **While you wait:** a line says what it is doing ("Searching the manuals: …").
    3. **After 20 to 45 seconds:** numbered steps (keep still, do not walk, no tourniquet, no cutting or sucking) with **Sources** listed under them.

    If you see all three, OTA works.

### A5. Stop

14. Click the PowerShell window and press **Ctrl+C**. Close the browser tab. To stop Ollama too, right-click the llama icon near the clock and choose **Quit Ollama**.

To start again later, repeat steps 4 and 11 only.

---

## Part B: Phone (Android, in Termux)

This is the Galaxy S24 Ultra setup. You need about 12 GB of free storage (our estimate), a USB cable, the laptop that holds the zip, and patience for step 9. We have only run it on the S24 Ultra, which has 12 GB of memory; a phone with much less may not hold the model.

**Typing commands in Termux:** every command below is one line. Type or paste one line at a time and press Enter. Do not paste several lines at once: Termux drops characters from long pastes.

### B1. Install Termux and its packages (needs internet)

1. **Install Termux from GitHub, not from the Play Store.** On the phone, open Chrome and go to <https://github.com/termux/termux-app/releases>. Find **v0.119.0-beta.3**, open **Assets**, and download the file whose name ends in `arm64-v8a.apk`. Open it and tap **Install** (Android first asks you to allow Chrome to install apps: allow it).
   *You should see* a new app, **Termux**. *(not re-run)*
2. **Let Termux run freely.** In Android **Settings → Apps → Termux → Battery**, choose **Unrestricted**.
3. **Open Termux.**
   *You should see* a black screen ending in `~ $`.
4. **Update Termux.** Type:
   ```
   pkg upgrade -y
   ```
   If it stops with a question about a file, press Enter to keep the default.
   *You should see* `~ $` again after a minute or two. *(not re-run)*
5. **Install the packages.** Two lines, one at a time. The first adds the Termux user repository, which the second needs for `python-pandas`:
   ```
   pkg install -y tur-repo
   ```
   ```
   pkg install -y python git ollama python-numpy python-scipy python-pandas python-pyarrow python-torch rust build-essential clang cmake ninja libjpeg-turbo openssl xxhash zstd unzip
   ```
   This is a large download.
   *You should see* `~ $` again with no line starting `E:`. This package list is the working phone's own; the order is our best reading of it. *(not re-run)*
6. **Check Python.** Type:
   ```
   python --version; pip --version; ollama --version
   ```
   *You should see* `Python 3.14.` and a number, a pip line, and `ollama version is` and a number. If `pip` is not found, type `pkg install -y python-pip`. If Python is **not 3.14**, stop here and tell us: `scripts/phone.sh` names `libpython3.14.so`, and the packages in step 9 were only run on 3.14.

### B2. Copy OTA onto the phone

7. **Let Termux see the phone's files.** Type:
   ```
   termux-setup-storage
   ```
   Tap **Allow** when Android asks.
   *You should see* that `ls ~/storage/downloads` now lists the phone's Download folder.
8. **Copy the zip over and unpack it.** Connect the phone to the laptop by USB. On the phone, pull down the notification shade, tap the USB notification and choose **Transferring files**. On the laptop, in File Explorer, drag `OTA_submission.zip` into the phone's **Download** folder. Then in Termux:
   ```
   unzip -q ~/storage/downloads/OTA_submission.zip -d ~
   ```
   This takes a few minutes.
   *You should see* that `ls ~/OTA` lists `README.md`, `models`, `src` and more. You can now delete the zip from Download. *(not re-run: we copied the files one by one, as in "If you clone the code instead" below)*

### B3. Set up (one time, needs internet)

9. **Install the Python packages.** Keep Termux on screen and the phone charging. Type:
   ```
   cd ~/OTA && pip install -r requirements-phone.txt
   ```
   **This takes a long time.** Several packages have no ready-made Android build, so the phone compiles them itself with rust and clang. We did not time it.
   *You should see* a last line starting `Successfully installed`. *(not re-run as one command: the working phone got these packages a few at a time)*
10. **Add the short `ota` command.** Type:
    ```
    echo "alias ota='bash ~/OTA/scripts/phone.sh'" >> ~/.bashrc; source ~/.bashrc
    ```
    *You should see* a short list of commands (`ota pull`, `ota stop`, `ota start`, …) when you type `ota`.
11. **The one online download.** `ota start` always runs offline, so the tokenizer and the search embedder (about 110 MB) must be fetched once by hand. Two lines, one at a time:
    ```
    export PYTHONPATH=~/OTA/src OTA_EMBEDDER=plain HF_HUB_DISABLE_XET=1 LD_PRELOAD="$PREFIX/lib/libpython3.14.so:$LD_PRELOAD"
    ```
    ```
    python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('Qwen/Qwen3.5-2B'); AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); print('ready')"
    ```
    *You should see* `ready` on the last line. *(not re-run on the phone: these are the same three loads the app makes, and the line runs on the laptop)*
12. **Give the model to Ollama.** Three lines, one at a time. The second must run inside the `models` folder, because the file it reads points at the model "in this folder":
    ```
    OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 ollama serve > ~/ollama.log 2>&1 &
    ```
    ```
    cd ~/OTA/models && ollama create ota-qwen35-q8 -f Modelfile.qwen35.q8_0.phone
    ```
    ```
    cd ~/OTA && ollama list
    ```
    *You should see* `success` after the second line, and a line `ota-qwen35-q8` after the third.

From here on the phone needs no internet.

### B4. Start

13. **Turn on flight mode** (Wi-Fi, mobile data and Bluetooth off). This is optional, but it is how you see that OTA runs offline.
14. **Put Termux and Chrome side by side.** Open **Recents**, tap the Termux icon at the top of its card, choose **Open in split screen view**, then pick **Chrome**. Termux must stay visible the whole time: with Chrome alone on screen, Android slows Termux down and an answer takes 150 seconds or more.
15. **Start OTA.** In Termux, type:
    ```
    ota start
    ```
    *You should see*, in this order: `Stopped: nothing left running.`, `Ollama: listening.`, `Ollama: ota-qwen35-q8 is there.`, `App: mode both.` and then a line with `http://localhost:8501`. If it says `Still running`, type `ota stop` until it says `Stopped: nothing left running.`, then `ota start` again.
16. **Open the screen.** In Chrome, go to `http://localhost:8501`. The page loads the model, the classifier and the index before it appears in full, so give it a minute or two.
    *You should see* a page titled **OTA** with a green badge "Offline: no network used" and, under it, a grey line "Offline Trail Assistant · …". A red box starting "The assistant didn't load" means a step above was missed: see "If something goes wrong".
17. **Warm it up.** Type `hi` in the box and send it.
    *You should see* a reply appear. On 6 Nov the first answer after a restart came 2 min 34 s after we opened Termux.

### B5. Check that it works

18. Tap **Trip details**, set **Country** to **Malaysia**, then type and send:

    > Snake bit my ankle 10 minutes ago, Malaysia, about 2 hours from the trailhead.

    Three things should happen:
    1. **At once:** a pop-up opens with the label **URGENT** and the number **999** in large type.
    2. **While you wait:** a line says what it is doing ("Searching the manuals: …").
    3. **After about half a minute to a minute:** numbered steps (keep still, do not walk, no tourniquet, no cutting or sucking) with **Sources** under them. In our Wi-Fi-off test on 6 Nov this answer took 28 seconds, and the three demo answers 28 to 42 seconds. Our own pass line is 120 seconds.

    If you see all three, OTA works on the phone.

The other two demo messages, and what each should show, are in `docs/WIFI_OFF_TEST.md` (Part A). The **GPS** button needs no extra app (no Termux:API): it uses Chrome's own location permission.

### B6. Stop

19. Tap the Termux half of the screen, tap **CTRL** in the row above the keyboard, then **c**. Then type:
    ```
    ota stop
    ```
    *You should see* `Stopped: nothing left running.` If it lists something as still running, type `ota stop` again.

To start again later, do steps 14 to 17 only. Between runs, `ota app` restarts just the screen and keeps the model loaded.

### If you clone the code instead of using the zip

This is how our own phone was set up. It needs access to the private repository. In place of step 8:

```
pkg install -y gh
```
```
gh auth login
```
```
gh repo clone joshualimquanxin/OTA ~/OTA
```
```
mkdir -p ~/OTA/models/router ~/OTA/data/index ~/OTA/data/processed
```

Then copy these from the unzipped folder on the laptop into the phone's **Download** folder over USB (the file, the folder, the two index files, the pieces file), and move each to its place:

```
cp ~/storage/downloads/ota-qwen35-q8_0.gguf ~/OTA/models/
```
```
cp -r ~/storage/downloads/20261104_router_4089ec ~/OTA/models/router/
```
```
cp ~/storage/downloads/chunks_400_*MiniLM-L6-v2.* ~/OTA/data/index/
```
```
cp ~/storage/downloads/chunks_400.jsonl ~/OTA/data/processed/
```

Later, `ota pull` (with Wi-Fi on) gets the latest code.

---

## If something goes wrong

| What you see | Why | What to do |
|---|---|---|
| **Phone:** answers take 150 s or more | Chrome is full screen, so Android has moved Termux to slower cores | Split screen, with Termux visible (step 14) |
| **Phone:** answers are slow (130 s or more) with no error, even in split screen | An `ollama serve` or `llama-server` from an earlier session is still running, and the app is talking to it | `ota stop` until it says `Stopped: nothing left running.`, then `ota start` |
| **Phone:** `Ollama: the port is taken` | The same leftover server | The same: `ota stop`, then `ota start` |
| **Phone:** the first load takes many minutes, or Termux closes by itself | The index files are missing from `~/OTA/data/index`, so the phone rebuilds the index itself | Check that `ls ~/OTA/data/index` shows two `chunks_400` files; if not, copy them again (step 8) |
| **Phone:** `No module named 'ota'` | A new Termux session has lost its settings | Start with `ota start`, not with `streamlit` directly: it sets them every time |
| **Phone:** a red box "The assistant didn't load" that mentions Hugging Face, "offline mode" or a file it cannot find | The one online download (step 11) did not finish | Turn Wi-Fi on, repeat step 11, then `ota start` |
| **Phone:** `Ollama has no ota-qwen35-q8` | The model was not created, or `ollama create` was run outside the `models` folder | Repeat step 12 |
| **Phone:** `MODE must be both, loop, langgraph or mcp` | A typo after `ota start` | Type `ota start` on its own |
| **Laptop:** `Ollama isn't running on this machine` in the chat | Ollama was quit | Start **Ollama** from the Start menu, then send the message again |
| **Laptop:** `Ollama has no model 'ota-qwen35-q8'` | Step 9 was skipped or failed | Repeat step 9 from `C:\OTA` |
| **Laptop:** a red box "The assistant didn't load" that mentions Hugging Face or "offline mode" | Step 10 did not finish | Press Ctrl+C, close PowerShell, open it again, and repeat steps 4, 10 and 11 with Wi-Fi on |
| **Laptop:** a red box "The assistant didn't load" that mentions `chunks_400.jsonl` or `models/router` | PowerShell is not in `C:\OTA`, or the zip was unpacked somewhere else | Repeat step 4, then step 11 |
| **Laptop:** `running scripts is disabled on this system` | You typed `.venv\Scripts\activate` | You do not need it: use the commands exactly as written, starting with `.venv\Scripts\` |
| **Either:** the hypothermia demo ("My friend is shivering hard and slurring his words…", Nepal, 3,000 m) gives altitude advice ("descend") instead of warming steps | Expected, not a setup fault. The answer depends on the date and time on the device; we measured hypothermia steps at 1 of 24 times of day (`results/demo1_clock_sweep.md`). The label **EMERGENCY** and **102** are right at every time | Nothing. Tap the **Hypothermia** card in the pop-up for the warming steps |
| **Either:** the water-and-heat question says the manuals don't cover it | The question gave no figures, so no tool can run | Give the hours, temperature and humidity, as in `docs/WIFI_OFF_TEST.md` (the 11 Nov version of demo 3) |
