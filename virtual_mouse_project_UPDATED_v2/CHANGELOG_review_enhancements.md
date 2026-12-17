# Implementation Changelog — Review-Recommended Enhancements

This update implements the five items requested after project review:
latency (gesture + voice), gesture/voice "bouncing", background-noise
handling, voice-engine stabilization, and admin authentication.

All changes are additive/refactoring to existing files (`virtual_mouse.py`,
`app.py`) plus one new file (`auth.py`). No new third-party dependencies
were introduced — authentication uses only Python's standard library
(`hashlib`, `hmac`, `secrets`).

## 1. Authentication (new: `auth.py`)

- Admin credentials are salted + hashed with PBKDF2-HMAC-SHA256
  (100,000 iterations) — never stored in plaintext.
- Failed logins lock the account for 60s after 5 consecutive failures.
- Every login attempt (success/failure/locked) is appended to
  `logs/auth_audit.log` with a timestamp — for audit review in a
  hospital/industrial deployment.
- **Dashboard (`app.py`)**: `/`, `/video_feed`, `/api/start`, `/api/stop`,
  and `/api/telemetry` are now behind `@login_required`. A `/login` page
  gates access; `/logout` clears the session.
- **Console (`virtual_mouse.py`)**: `main()` now calls
  `_console_admin_gate()` before starting the camera or voice threads —
  a person running the script directly is prompted for admin
  credentials, with the same lockout/audit behavior.
- **First-run setup**: `python auth.py --set-admin` (interactive,
  password never echoed).
- **Dev-only bypass**: `VM_REQUIRE_AUTH=0` skips the console gate — off
  only via an explicit, documented environment variable; the default is
  secure.

## 2. Latency (gesture pipeline)

- **`FrameGrabber` class**: reads camera frames on a dedicated thread and
  always exposes only the newest one. Previously, a synchronous
  `cap.read()` in the main loop meant any processing slower than the
  camera's frame interval caused a growing backlog of stale buffered
  frames — perceived as rising latency over a session even though FPS
  looked fine.
- **`model_complexity=0`** (MediaPipe's fastest hand-landmark model),
  configurable via `VM_MODEL_COMPLEXITY`.
- **Downscaled inference**: frames are resized to `VM_PROCESS_WIDTH`
  (default 640px) before being passed to MediaPipe; landmark output is
  resolution-independent (normalized 0–1 coordinates) so this doesn't
  affect cursor-mapping accuracy, only inference speed.
- **Stage-level telemetry**: `latency_capture_ms`, `latency_inference_ms`,
  and `voice_latency_ms` are now reported alongside the existing
  `latency_ms`, so the dashboard can show *where* time is going instead
  of only the total.

## 3. Bouncing / debounce (gesture + voice)

- **Gesture**: the old code shared a single `click_cooldown` /
  `last_click_time` between left-click and right-click, so firing one
  could suppress the other for up to 0.35s — itself a source of
  "wrong action" bounce. Each discrete action (`left_click`,
  `double_click`, `right_click`, `drag_toggle`) now has its own entry in
  `ACTION_COOLDOWN_S` and its own timer in `last_action_time`.
- **Voice**: a new `VOICE_COMMAND_COOLDOWN_S` (default 1.2s) prevents the
  same recognized command from firing twice in quick succession (e.g.
  from an echo or a repeated trailing word across two `listen()` windows).

## 4. Background noise handling (voice)

- `recognizer.dynamic_energy_threshold = True` — the energy threshold
  now adapts continuously instead of being frozen at the level measured
  once at startup.
- **Periodic re-calibration**: every `AMBIENT_RECALIBRATION_INTERVAL_S`
  (default 45s), a brief (0.4s) `adjust_for_ambient_noise()` re-run
  happens between `listen()` calls — tracks noise drift (HVAC cycling,
  a door, a cart) over a long session instead of only calibrating once.
- `pause_threshold` and `non_speaking_duration` tightened (0.5s / 0.3s)
  for snappier end-of-utterance detection — directly reduces perceived
  voice latency for this system's short, closed command vocabulary.

## 5. Voice-engine stabilization

- **`_voice_thread_watchdog()`**: wraps `listen_for_commands()`. Any
  exception that escapes the per-utterance error handling (mic
  unplugged, driver crash) is caught, logged, and the voice engine is
  automatically restarted after a short backoff — previously, this class
  of failure silently killed voice control for the rest of the session.
- Restart-rate limiting: after 5 restarts within 60s, backoff slows to
  15s between attempts (rather than spinning) — handles a genuinely
  disconnected microphone without pegging the CPU.
- **Camera-side counterpart**: a single missed camera frame no longer
  stops the whole engine; only a sustained ~2s outage does.

## Testing performed in this update

- All modules import successfully and produce no syntax errors.
- `FrameGrabber` unit-tested against a mocked camera (threaded read,
  clean release).
- `_console_admin_gate()` tested both with a real (test) admin account
  and with the `VM_REQUIRE_AUTH=0` dev bypass.
- `_voice_thread_watchdog()` tested against a mocked `listen_for_commands`
  that always raises — confirmed it restarts repeatedly without crashing
  the process, and correctly backs off after repeated failures.
- The per-action cooldown fix was verified against the specific bug it
  fixes (an unrelated action's cooldown no longer blocks a different
  action).
- **Not yet tested**: end-to-end behavior against a real camera and
  microphone. That requires running on a machine with actual hardware —
  this sandboxed environment has neither. Please run a short manual pass
  through Table III (Functional Test Cases) in the research paper after
  installing on your own machine, and let me know the results.
