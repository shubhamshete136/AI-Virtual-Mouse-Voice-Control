# AI Virtual Mouse & Voice Control System

> **Updated version — read first.** See `CHANGELOG_dashboard_voice_gesture.md` and the
> "Windows quick start" below. The older sections further down remain valid background.

## Windows quick start
```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python auth.py --set-admin
```
1. Download **vosk-model-small-en-us-0.15** (alphacephei.com/vosk/models), unzip so this exists:
   `models\vosk-model-small-en-us-0.15\am\` (or set `VOSK_MODEL_PATH`).
2. Keep `mediapipe==0.10.14` (do not upgrade).
3. (Recommended) `set VM_HOST=127.0.0.1` so only this PC can open the dashboard.
4. `python app.py` → open http://localhost:5000 → log in → **Start System**.
5. Check the header chips: **Camera**, **Mic**, **Vosk** each report separately. Say "left click", show a palm.
6. Stop with **Stop System**, then Ctrl+C in the terminal.

Useful settings (environment variables, all optional): `VM_CAMERA_INDEX`, `VM_CAMERA_BACKEND` (auto|dshow|msmf),
`VM_MIC_INDEX`, `VM_VOICE_MIN_CONF` (0.5), `VM_VOICE_COOLDOWN_S` (1.2), `VM_VOICE_GRAMMAR` (1/0),
`VM_DEADZONE_PX`, `VM_PINCH_RELEASE`, `VM_DOUBLE_CLICK_WINDOW`, `VM_SCROLL_DEADZONE`, `VM_PREVIEW_WIDTH`.
The Configuration page shows the values actually in use.

## Checks and tests
- `python voice_engine.py --list-devices` / `--test-mic` — microphone check without the dashboard.
- `python -m unittest tests.test_voice_engine tests.test_gesture_logic` — logic tests (fake mic/camera; no hardware needed).
- `python tools/voice_eval.py --live --reps 3` or `--manifest file.csv` — measure YOUR voice accuracy, false activations and decode time.

## Troubleshooting
| Symptom | Likely cause / fix |
|---|---|
| Camera chip red, "could not be opened" | Close Zoom/Teams/Camera app; Windows Settings → Privacy → Camera; try `set VM_CAMERA_BACKEND=dshow` or `VM_CAMERA_INDEX=1` |
| Vosk chip red "model not found" | Model folder path wrong → see step 1 or set `VOSK_MODEL_PATH` |
| Mic chip red | `python voice_engine.py --list-devices`, then `set VM_MIC_INDEX=<n>`; check Privacy → Microphone |
| "PyAudio" import error | `pip install PyAudio==0.2.14` (needs a matching wheel for your Python version) |
| Command heard but not run | Log shows "Rejected (confidence…)" → lower `VM_VOICE_MIN_CONF` a little; "not a command" → say the exact phrase |
| Phrase never recognised | Log lists phrases whose words are missing from the model; use another phrase in `commands.json` |
| Cursor jittery / clicks drift | Better light, hand 40–70 cm away; raise `VM_DEADZONE_PX` to 4–5 |
| Page redirects to login repeatedly | Session expired (30 min idle) → log in again |

---


A real-time, privacy-first hands-and-voice computer interface: control your
mouse cursor with hand gestures via webcam, and issue voice commands that
are transcribed **fully offline** — no cloud APIs required for normal
operation.

Built with MediaPipe (hand tracking), OpenCV, scikit-learn (optional
learned gesture classifier), Vosk (offline speech recognition), PyAutoGUI
(OS input), and a Flask dashboard.

---

## What's in this project

| File | Purpose |
|---|---|
| `virtual_mouse.py` | Core real-time engine: camera capture, hand tracking, gesture classification, cursor control, offline voice assistant. |
| `controller.py` | `Controller` class — every OS-level action (mouse, keyboard, window/app, browser, system) in one place, shared by both the gesture loop and the voice command dispatcher. |
| `app.py` | Flask backend — dashboard, process control (start/stop), live telemetry API, MJPEG camera stream. |
| `templates/index.html` | The dashboard UI (live feed, gesture/voice/performance panels). |
| `collect_gesture_data.py` | Live tool to record correctly-labeled gesture landmark data from your own webcam. |
| `train_model.py` | Trains an SVM on collected CSV landmark data → `model/gesture_svm.joblib`. |
| `extract_landmarks.py`, `train_from_images.py` | Alternative training entry points if you have your **own** labeled photo dataset (see caveat below). |
| `calibration.json` | Auto-generated personalized ROI / click sensitivity (created via in-app calibration, see below). |
| `dataset/preprocessed_dataset/` | Bundled sample data — **not directly usable for training**, see note below. |
| `utils.py` | CSV loading helpers used by `train_model.py`. |

---

## ⚠️ About the bundled `dataset/preprocessed_dataset/`

These images (`01`–`05`) are pre-rendered skeleton *visualizations*
(red dots + lines on a black background) — not photographs. MediaPipe's
hand detector finds **zero hands** in them, and their pixel dot/line
structure was tested and does not reliably reconstruct back into
identified MediaPipe landmarks (the palm region has extra connecting
edges that break simple graph-matching approaches). This isn't a guess —
it was empirically verified: 0/25 sample images across all five folders
returned a MediaPipe hand detection.

**Use `collect_gesture_data.py` instead** (see below) — it produces
correctly-labeled data through the exact same pipeline the runtime uses,
with zero ambiguity.

---

## Setup

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux / macOS
   venv\Scripts\activate           # Windows

   pip install -r requirements.txt
   ```

   **Linux only:** `PyAudio` (used for the microphone) needs system audio
   headers before it will build:
   ```bash
   sudo apt-get install portaudio19-dev
   pip install pyaudio
   ```

   **MediaPipe version matters.** This project pins `mediapipe==0.10.14`
   in `requirements.txt` deliberately — newer builds have removed the
   legacy `mp.solutions.hands` API this project (and most current
   tutorials) rely on. Don't `pip install --upgrade mediapipe`.

2. **Offline voice control (recommended, optional):**
   Voice commands run fully locally via [Vosk](https://alphacephei.com/vosk/models)
   — no audio ever leaves your machine.
   ```bash
   mkdir -p models
   cd models
   # download vosk-model-small-en-us-0.15 (~40MB) from the link above, then:
   unzip vosk-model-small-en-us-0.15.zip
   ```
   The app looks for the model at `models/vosk-model-small-en-us-0.15` by
   default; override with the `VOSK_MODEL_PATH` environment variable if
   you place it elsewhere. **Without a model, gesture control still works
   fully** — voice commands are simply skipped, with a one-time console
   message explaining why (no silent cloud fallback). Set
   `ALLOW_CLOUD_VOICE_FALLBACK=1` only if you explicitly want to fall back
   to Google's cloud speech API when no local model is present.

3. **(Optional but recommended) Train a personalized gesture model:**
   ```bash
   python collect_gesture_data.py
   ```
   Press `1`–`6` to select a gesture (idle / move / left_click /
   right_click / scroll / drag), `SPACE` to capture a labeled sample,
   `q` to finish. Aim for 150–300 samples per gesture, varying your hand's
   distance and angle from the camera. Then:
   ```bash
   python train_model.py --data_dir dataset/collected --model_out model/gesture_svm.joblib
   ```
   `virtual_mouse.py` auto-detects `model/gesture_svm.joblib` at startup
   and uses it — with a **per-frame confidence gate**: if the trained
   model is unsure about a frame, it falls back to the deterministic
   rule-based classifier rather than risk a wrong action. If you skip
   this step entirely, the rule-based classifier runs on its own — this
   is not required for the system to work.

4. **Run the dashboard:**
   ```bash
   python app.py
   ```
   Open http://127.0.0.1:5000 and press **Start**. The live camera feed,
   gesture state, voice channel, and performance metrics all update in
   real time.

5. **Calibration:** while `virtual_mouse.py`'s window is focused (or, in
   dashboard/headless mode, on first run defaults apply), press `C` to
   record 3 seconds of your natural pointing range — this saves
   `calibration.json` with a personalized ROI and click sensitivity so
   cursor mapping fits your desk setup and camera distance. Press `Q` to
   quit a standalone run.

You can also run the gesture engine standalone, without the dashboard:
```bash
python virtual_mouse.py
```

---

## Gesture vocabulary

| Gesture | How | Action |
|---|---|---|
| Move | Index finger extended, others curled | Cursor follows fingertip |
| Left click | All four fingers extended | Click (two in quick succession → double-click) |
| Right click | Thumb + index pinch | Right-click |
| Scroll | Index + middle extended | Scroll, speed scales with distance from center |
| Drag | Thumb + middle pinch, index extended | Press-and-hold left button while moving |
| Idle | Hand closed / fist | No action |

Voice commands (offline, defined in `commands.json`, loaded and merged
over `virtual_mouse.py`'s built-in defaults) cover 37 commands across
five categories, all dispatched through `controller.py`:

| Category | Commands |
|---|---|
| Mouse (9) | move, left click, double click, right click, scroll up/down, drag, drop, back/forward |
| Applications (8) | open Chrome/VS Code/Notepad/Calculator/File Explorer, close application, minimize, maximize |
| Keyboard (8) | copy, paste, cut, undo, redo, select all, enter, escape |
| Browser (6) | new tab, close tab, refresh, next tab, previous tab, address bar |
| System (6) | volume up/down, mute, screenshot, lock, open settings |

Say the phrase naturally (e.g. "open chrome", "volume up", "close tab") —
matching is longest-phrase-first, so a short trigger word can't
accidentally fire on a longer command that happens to contain it. Add or
edit trigger phrases in `commands.json`; it's merged over (not replacing)
the built-in defaults, so a partial file can't accidentally break commands
you didn't edit.

Volume and screenshot use `pyautogui`'s standard keys and work
out of the box. **Brightness control** needs the optional
`screen-brightness-control` package (already in `requirements.txt`) and
only works on Windows/some Linux setups — it fails gracefully with a
console message if unsupported on your machine, gesture/voice control
otherwise unaffected. **Lock** and **open settings** are platform-
dispatched (Windows primary, Linux/macOS best-effort).

---

## Architecture notes / what makes this "hybrid"

- **Scale-normalized thresholds:** pinch/click distances are normalized
  by in-frame palm size (wrist-to-middle-MCP), so detection doesn't break
  when you move closer to or farther from the camera.
- **Temporal + confidence-gated gesture stabilizer:** raw per-frame
  classifications are smoothed over a short window, and discrete actions
  (click, double-click, drag start/stop) require a minimum hold duration
  before firing — this is what prevents false activations during
  gesture transitions.
- **Adaptive cursor sensitivity:** a Kalman filter whose effective
  smoothing loosens with cursor velocity — fast sweeps feel responsive,
  slow precise movement stays stable.
- **SVM + rule-based hybrid:** if you've trained a model, it's used when
  confident; the geometric rule-based classifier is the fallback both
  when no model exists and when the model itself is unsure.
- **Action-lock arbitration:** the gesture loop and the voice-command
  thread both dispatch OS input events; a shared lock serializes them so
  they can't issue conflicting mouse/keyboard events at the same instant.
- **Error recovery:** a brief hand-tracking dropout doesn't reset state;
  a longer one safely releases any held drag rather than leaving the
  mouse button stuck down.

None of the above are claimed to be research novelties — they're
engineering hardening on top of the standard MediaPipe-based
virtual-mouse pattern used across the 2020–2026 literature. What *is*
your own measured contribution is whatever numbers you get from running
step "Testing" below on your own hardware.

---

## Testing on your hardware (do this — numbers below are not fabricated for you)

This project was developed and verified in a sandboxed environment with
**no physical camera or microphone**, so gesture accuracy, FPS on real
video, and voice accuracy numbers cannot be honestly reported here. What
*was* verified in that environment: the full Flask↔subprocess lifecycle,
MediaPipe/OpenCV/EGL initialization, the gesture-classification logic
(unit-tested with synthetic landmark data), the offline-ASR fallback
logic, and graceful error handling when hardware is absent.

On your machine, with a webcam and mic connected, run:
```bash
python virtual_mouse.py
```
and check the on-screen HUD (FPS, confidence, latency) or the dashboard's
Performance panel. For a before/after comparison for a report, sample:
- Gesture recognition accuracy (confusion matrix if you use
  `collect_gesture_data.py` to build a held-out test set)
- False-activation rate (unintended clicks per minute of idle/move-only
  use)
- End-to-end latency (`latency_ms` in telemetry)
- FPS under typical lighting
- Voice command accuracy and response latency (compare
  `ALLOW_CLOUD_VOICE_FALLBACK=1` vs Vosk if you want a cloud-vs-offline
  comparison — mind the privacy trade-off if you do)

---

## Troubleshooting

- **Camera won't open:** ensure no other application is using it, and
  that your OS granted camera permission to the terminal/Python.
- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`:**
  you have a mediapipe version that dropped the legacy API — run
  `pip install mediapipe==0.10.14`.
- **PyAudio fails to build (Linux):** install `portaudio19-dev` first
  (see Setup step 1).
- **Voice control silently does nothing:** check the console for
  `[VOICE] No Vosk model found...` — download the model (Setup step 2).
- **pyautogui mouse events have no effect (macOS):** grant Accessibility
  permissions to your terminal/Python in System Settings.
- **Mouse button seems stuck after a crash:** unlikely with the current
  error-recovery handling, but if it happens, click once manually — the
  gesture loop releases any held button on both hand-loss and shutdown.
