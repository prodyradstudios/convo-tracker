# run-system

> How to run Convo Tracker on your own computer. Exported from the doc at <https://claude.ai/artifact/7L8MrnBaxuyaA1g4kwsWmb> on 2026-11-03; update this file when the setup changes.

Install once, then start the server and open http://localhost:8000.

## Update an existing installation

Restarting the server does not download changes from GitHub. If a new feature
is missing, update your existing checkout before following **Run**. Do not clone
another copy over your current installation.

1. Stop the running server with **Ctrl+C**. Open a terminal in your existing
   `convo-tracker` repository root (the folder containing `frontend` and `backend`).
2. Check the checkout and update `main`:

```bash
git rev-parse --show-toplevel
git status --short --branch
git switch main
git pull --ff-only origin main
git log -1 --oneline
git grep -n audio-source HEAD -- frontend/index.html
```

The last command should show the Audio input selector in the committed HTML.
If switching or pulling fails because of local changes or diverging branches,
keep those changes and inspect the error; do not reset or delete the checkout.
The old `claude/keen-cannon-sxbxab` branch is no longer the installation target.

3. Refresh the packages, still from the repository root. On a Mac:

```bash
source .venv/bin/activate
python -m pip install -r backend/requirements-ml.txt
```

On Windows:

```powershell
.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

If you chose the smaller install, use `requirements.txt` instead of
`requirements-ml.txt`. If your `.venv` is inside `backend`, write `backend/.venv`
instead of `.venv`. Your voice samples remain in `backend/data`.
4. Follow **Run** from this same checkout, then hard-refresh the browser with
   **Ctrl+Shift+R** (Windows/Linux) or **Cmd+Shift+R** (Mac).

If Audio input is still missing, run this with the virtual environment active
from the `backend` directory:

```bash
python -c "from app.main import FRONTEND_DIR; print(FRONTEND_DIR)"
python -c "from urllib.request import urlopen; print('audio-source' in urlopen('http://127.0.0.1:8000/').read().decode())"
```

The first command identifies this checkout's frontend directory. The second
checks the HTML actually served on port 8000: `False` means it is serving an
older frontend, possibly from another checkout or an old server process. If it
is `True`, check that the browser uses this same address and hard-refresh it.
If the new server reports that port 8000 is already in use, it did not replace
the old server; stop the old process in its terminal before restarting.

## Requirements

You need Python 3.11 to 3.13 (3.12 recommended), git, a Chromium-based browser, and a microphone or a shareable computer-audio source. Newer or older Pythons may lack prebuilt packages, and the install then fails trying to compile them.

| Item | Requirement | Check |
| --- | --- | --- |
| Python | 3.11, 3.12 or 3.13 (Intel Mac: 3.11 or 3.12) | `python3 --version` |
| OS | macOS (Apple Silicon or Intel), Linux, or Windows | none |
| Browser | Chrome or Edge (Safari and Firefox untested) | none |
| Audio input | Microphone, or browser-shared tab/system audio; support depends on browser and OS | Choose **Audio input** in the app |
| Disk | About 3 GB for PyTorch and models | none |
| Network | Internet on first start, to download the models from Hugging Face | none |

On a Mac without Python 3.12, install it with Homebrew: `brew install python@3.12`.

## Install

Install once, from the repo root. Every command below assumes you are in the `convo-tracker` folder unless it says otherwise.

1. Get the code:

```bash
git clone https://github.com/prodyradstudios/convo-tracker.git
cd convo-tracker
```

2. Use the current `main` branch: `git switch main`.
3. Create and activate a virtual environment with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` instead. Your prompt should now start with `(.venv)`.

4. Install the packages. This takes a few minutes.

| OS | Command |
| --- | --- |
| macOS | `pip install -r backend/requirements-ml.txt` |
| Linux / Windows | `pip install -r backend/requirements-ml.txt --extra-index-url https://download.pytorch.org/whl/cpu` |

The extra index on Linux and Windows gets the smaller CPU-only PyTorch. For a smaller install with real transcription, install `backend/requirements.txt` instead; it uses Whisper for words and the basic MFCC speaker matcher. Speech-duration placeholders require explicitly setting `CT_TRANSCRIBER=null` and are intended only for interface development.

To update later, follow **Update an existing installation** above.

## Windows (PowerShell)

On a Windows laptop, use these PowerShell commands for the whole setup; everything else in this guide is the same. They call the environment's own Python (`.venv\Scripts\python.exe`) directly, so they work even when activation is blocked and `pip` or `python` is "not recognized".

1. Install Python 3.12 and Git (skip what you have). Close and reopen PowerShell afterwards.

```powershell
winget install Python.Python.3.12
winget install Git.Git
```

2. Get the code and create the virtual environment:

```powershell
git clone https://github.com/prodyradstudios/convo-tracker.git
cd convo-tracker
py -3.12 -m venv .venv
.venv\Scripts\python.exe --version
```

3. Install the packages (CPU-only PyTorch):

```powershell
.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

4. Start the server, then open http://localhost:8000 in Chrome or Edge:

```powershell
cd backend
..\.venv\Scripts\python.exe -m app
```

5. Change a setting by setting it first, in the same window:

```powershell
$env:CT_MATCH_THRESHOLD = "0.25"
..\.venv\Scripts\python.exe -m app
```

The setting lasts until you close that PowerShell window. To run the tests, from the `backend` folder: `..\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`, then `..\.venv\Scripts\python.exe -m pytest -q`.

To use the short `pip` and `python` commands instead, activate once per window with `.venv\Scripts\Activate.ps1`; your prompt then starts with `(.venv)`. If activation says running scripts is disabled, see the first row below.

**Windows-only errors**

| Symptom | Fix |
| --- | --- |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer Y, then activate again |
| `WinError 1314` / `A required privilege is not held by the client` | An older copy of the app: Windows blocked it from linking the voice model files. Follow **Update an existing installation**, then start again |
| `py` or `python` is not recognized | Reopen PowerShell after installing Python; or reinstall from python.org with "Add python.exe to PATH" ticked |
| `WinError 126` or a missing `.dll` when starting | Install the Visual C++ runtime: `winget install Microsoft.VCRedist.2015+.x64`, then retry |
| Windows Firewall prompt on first start | Choose **Cancel** or private networks only; the app only needs `localhost` |

Using Command Prompt instead of PowerShell: activate with `.venv\Scripts\activate.bat`, and set a variable with `set CT_MATCH_THRESHOLD=0.25` on its own line before `python -m app`.

## Run

From the repo root, activate the virtual environment and start the server from the `backend` folder (on Windows, use step 4 of **Windows (PowerShell)**), then use the app at http://localhost:8000. To receive new features, complete **Update an existing installation** first; these startup commands do not update the code.

1. Start the server:

```bash
source .venv/bin/activate
cd backend
python -m app
```

2. Wait for `Uvicorn running on http://127.0.0.1:8000`. The first start downloads the Whisper `base.en` and ECAPA models (a few hundred MB), so it can take a few minutes. Later starts take seconds.
3. Open **http://localhost:8000** in Chrome or Edge. Choose **Microphone** or **Computer audio** under **Audio input**; this applies to both enrollment and listening. Allow microphone access or choose an audio-capable share when prompted. Audio capture needs `localhost` or HTTPS.
4. Check the footer. It should name `ecapa` (or `mfcc` for the basic speaker matcher) and `whisper`. If it says `null`, transcription was explicitly disabled; remove `CT_TRANSCRIBER=null` or set it to `whisper`, then restart. Model load failures now stop startup rather than silently substituting speech durations.
5. **Enroll** each person in the People panel: type a name, press **Record**, capture that person speaking alone for about 8 seconds, press **Stop**. Use the source where that person is heard; remote people should be enrolled from shared computer audio. Add 2 to 3 samples per person with **+ sample**: one normal, one louder or more animated, one quieter.
6. **Listen**: press **Start listening** and begin the conversation. Computer-audio mode opens the sharing chooser again; reselect the desired source and enable audio. Each line appears with the speaker's name a second or two after they pause, and interruptions become separate lines.
7. Press **Stop listening** when done. **Export** downloads the transcript as a `.txt` file.

To stop the server, press **Ctrl+C** in the terminal. Enrolled voices are saved in `backend/data/speakers.json` and come back on the next start; **Remove all** in the People panel deletes them.

## Capture Discord or other computer audio

**Audio input** selects one source for both the People enrollment recorder and live listening. **Microphone** records your local microphone. **Computer audio** records only the audio supplied by the browser sharing chooser; it does not add your microphone.

1. Open Discord in a browser tab when possible. Select **Computer audio** in Convo Tracker.
2. Enroll each remote speaker separately: enter their name, press **Record**, choose the Discord tab in the sharing dialog, and enable **Share audio**. Have only that person speak for about 8 seconds, then stop. Repeat for the next person. Use the same audio source for enrollment and the conversation.
3. Press **Start listening**, choose the Discord tab again, and enable **Share audio**. A fresh selection is required for every enrollment sample and every listening session; browser sharing permission is not saved by the app.
4. Press **Stop listening** to finish, or stop sharing with the browser controls. Starting again opens a new chooser.

For **native Discord** or other desktop apps, the browser may offer **Entire screen** with system audio. Use it only when the chooser offers an audio-sharing option for your browser and OS. Sharing a window or screen does not guarantee an audio track. If native-app/system audio is unavailable, run Discord in a browser tab and share that tab's audio. Browser and operating-system capture capabilities vary; no universal native-app support is assumed.

The browser requires selecting a video surface (tab/window/screen) as part of its display-sharing permission, even though Convo Tracker processes and sends only audio. The local microphone is not mixed into Computer audio, so your own voice will not be transcribed unless the shared source already contains it. During enrollment, everyone except the named speaker must stay quiet.

If the selected share has no audio track, the app shows an error rather than starting silent capture. Retry with an audio-capable tab or system-audio source and enable **Share audio**. Unsupported browsers show an explanatory error. Computer-audio capture uses the existing browser audio processing and backend API; no new Python packages, browser extension, Discord bot, or application dependency is needed.

## Configuration

The defaults work for most rooms. To change a setting, put it before the start command, for example `CT_MATCH_THRESHOLD=0.25 python -m app`. Invalid values stop the server at startup with a message naming the variable.

| Variable | Default | When to change it |
| --- | --- | --- |
| `CT_MATCH_THRESHOLD` | `0.30` (ECAPA) | Lower (0.25) if too many lines are Unknown; raise (0.35) if people get mixed up |
| `CT_SILENCE_MS` | `700` | Pause that ends a line; lower for fast back-and-forth |
| `CT_TURN_MIN_S` | `1.0` | Shortest interruption that becomes its own line |
| `CT_WHISPER_MODEL` | `base.en` | `small.en` for better transcripts (slower); a name without `.en` for other languages |
| `CT_DEVICE` | `cpu` | `cuda` on a machine with an NVIDIA GPU |
| `CT_ENROLL_AUGMENT` | `1` | `0` to store only the original samples (faster enrollment) |
| `CT_ADAPT` | `1` | `0` to stop learning voices during the conversation |
| `CT_PORT` / `CT_HOST` | `8000` / `127.0.0.1` | Run on another port, or `0.0.0.0` to expose on your network |
| `CT_DATA_DIR` | `data` | Where enrolled voices are saved |

The full list, including `CT_MAX_UTTERANCE_S`, `CT_TURN_WINDOW_S` and `CT_TURN_HOP_S`, is in `backend/README.md`.

## Run the tests

The automated tests need no microphone and no AI models; they use synthetic voices and stand-in models. Every test should pass. Run these from the repo root:

```bash
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cd backend
python -m pytest -q
```

## Troubleshooting

Most problems come from the wrong Python version, the wrong folder, or an inactive virtual environment.

| Symptom | Cause | Fix |
| --- | --- | --- |
| Audio input / Computer audio selector is missing | An older checkout or cached frontend is being served | Follow **Update an existing installation**, verify `git grep` and the served-HTML check, then hard-refresh the browser |
| `pkg-config is required for building PyAV` | Python too new or too old for the prebuilt packages | Delete `.venv` and recreate it with `python3.12`, then reinstall |
| `No module named 'uvicorn'` | The install failed or the venv isn't active | Activate the venv (`(.venv)` in the prompt) and rerun the install |
| `No such file or directory: .venv/bin/activate` | You are inside `backend`, or `.venv` was created there | `cd ..` first; if `.venv` is inside `backend`, use `source backend/.venv/bin/activate` from the repo root |
| `Numpy is not available` or `compiled using NumPy 1.x` (Intel Mac) | PyTorch for Intel Macs cannot use NumPy 2 | Update the code, then rerun the `requirements-ml.txt` install |
| `Could not open requirements file: backend/requirements-ml.txt` | You are already inside `backend` | Drop the `backend/` prefix, or `cd ..` first |
| Footer says `mfcc` | Basic speaker matcher is active; real transcription still works | Install ECAPA extras if better speaker recognition is needed |
| Footer says `null`, or lines show `[speech …s]` | `CT_TRANSCRIBER=null` explicitly disables transcription | Remove that setting or use `CT_TRANSCRIBER=whisper`, then restart |
| Startup says Whisper cannot load | Missing runtime, blocked model download, or incompatible device | Install `backend/requirements.txt`, allow Hugging Face model downloads, use `CT_DEVICE=cpu`, or point `CT_WHISPER_MODEL` at a downloaded model directory |
| Terminal warning mentioning `huggingface.co` | No internet on first start, or a proxy blocks it | Connect and restart; later starts work offline |
| Computer audio unavailable | Browser or OS does not support the requested tab/system audio | Try current Chrome/Edge with Discord in a browser tab; choose the tab and enable **Share audio** |
| Shared source has no audio | Audio was not enabled, or that window/screen cannot share audio | Choose an audio-capable tab or supported system-audio share and enable audio; recording will not start without an audio track |
| Your own voice is missing from Computer audio | The shared source does not contain your microphone | Computer audio does not mix in the local microphone; choose Microphone when you want to record that source instead |
| Mic blocked or no prompt | Page not opened on `localhost`, or permission denied earlier | Use http://localhost:8000; reset site permissions in the browser |
| `Address already in use` | Another server is on port 8000 | Stop it, or start with `CT_PORT=8001 python -m app` |
| Lines labeled Unknown | Voice far from the enrollment samples | Add samples with **+ sample**, or lower `CT_MATCH_THRESHOLD` |
| Two people merged into one line | They talked at the same time | Known limit: overlapping speech is not separated |
| Mic doesn't work from another device | Browsers only allow the mic on `localhost` or HTTPS | Use the computer running the server, or put it behind HTTPS |
