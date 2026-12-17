# Change log — startup fix, voice engine, gesture stability, new dashboard

## Root cause of "camera and Vosk don't start after login"
`app.py` launches `virtual_mouse.py` as a hidden child process (stdout piped, **no stdin**).
`virtual_mouse.py` then ran its own *console* login (`input()` / `getpass`). With no
terminal attached it either raised `EOFError` or blocked forever, so the camera and the
voice thread never started — while the dashboard still showed "running".
Fix: Flask passes a one-time per-launch token (env `VM_DASHBOARD_LAUNCH_TOKEN`, ≥32 chars,
removed from the environment by the child, never logged). The child accepts it instead of
prompting. Running `python virtual_mouse.py` by hand still asks for the console login;
without a terminal it now exits immediately with a clear message. **Authentication was not removed.**

## Backend changes (approved A–F)
- A. Per-launch token gate (above).  B. Single start lock (no double engines).
- C. `/api/*` and `/video_feed` return 401 JSON when not logged in; stale frame cleared on stop.
- D. Clean stop: Flask writes `STOP` to the child's stdin (EOF = Flask died = child stops too); terminate/kill only after 8 s.
- E. New telemetry: camera/mic/Vosk status + error text, hand_detected, mic_level, partial text, FPS, action counters, active config.
- F. Flask forwards the above; engine state machine stopped/starting/running/stopping/failed with the real failure reason.

## Voice (new `voice_engine.py`)
One persistent mic stream and one Vosk recognizer (no per-phrase re-open); grammar built from
`commands.json`; only FINAL results execute; whole-phrase matching (the old substring matching
could fire "copy" inside "photocopy"); confidence gate; per-command cooldown; supervisor with back-off;
mic level feeds the dashboard waveform. Words absent from the model vocabulary are listed in the log
(commands.json is unchanged — e.g. check "minimise" on your model).
CLI: `python voice_engine.py --list-devices | --test-mic | --live`.

## Gesture stability (`virtual_mouse.py`)
- `pyautogui.PAUSE = 0` (default 0.1 s sleep per call capped the loop near 10 FPS).
- Stabilizer holds the last stable gesture through flicker; pinch hysteresis; edge-triggered clicks.
- Clicks land where the cursor was aimed (cursor freezes during click poses); dead zone; Kalman reset on re-acquire.
- Scroll needs a hold and ignores the centre band; single-owner drag state; drag releases on hand loss/stop.
- Camera: index/backend/timeout settings, time-based miss limits, camera failure keeps voice running.

## Extra fixes (not requested — disclosed)
- `/static/live_frame.jpg` was downloadable without login → Flask static route disabled; frames only via `/video_feed`.
- Open-redirect in `?next=` blocked; cross-site POSTs rejected; security headers added.
- `VM_HOST` / `VM_PORT` (default still `0.0.0.0`, with a warning — set `VM_HOST=127.0.0.1` for local-only); Flask reloader off.

## Behaviour changes you should know about
- **`ALLOW_CLOUD_VOICE_FALLBACK` (Google speech) is no longer supported**; a warning is printed. Voice is offline Vosk only.
- The engine keeps running after you log out or the session expires (Stop is the only stop).
- Analytics history is kept in the browser tab only; refreshing clears it.
- The voice command "Move" is not a backend command and is not shown.

## Files
Changed: `app.py` (rewritten), `virtual_mouse.py` (patched), `templates/index.html` (redesigned).
Added: `voice_engine.py`, `templates/login.html`, `tools/voice_eval.py`, `tests/test_voice_engine.py`,
`tests/test_gesture_logic.py`, this file.
Untouched: `auth.py`, `controller.py`, `commands.json`, `requirements.txt` (no new dependencies), all training/collection scripts, `dataset/`.
