import cv2
import mediapipe as mp
import numpy as np
import os
import pyautogui
import time
try:
    import speech_recognition as sr   # legacy; the voice engine no longer needs it
except ImportError:
    sr = None
import sys
import signal
import threading
import json
import collections
import io
import wave
import getpass

from controller import Controller
import auth
import voice_engine

# ---------------------------------------------------------------------
# TUNABLES: latency / responsiveness
# ---------------------------------------------------------------------
# MediaPipe model_complexity: 0 = fastest (fewer landmark-model params),
# 1 = default, more accurate but slower per frame. 0 is the right choice
# for a real-time control loop where a few percent of landmark precision
# matters far less than shaving milliseconds off every single frame.
# Override with VM_MODEL_COMPLEXITY=1 if a slower/older webcam benefits
# from the extra accuracy more than it costs in latency.
MODEL_COMPLEXITY = int(os.environ.get("VM_MODEL_COMPLEXITY", "0"))

# Downscale the frame actually handed to MediaPipe for inference (the
# original-resolution frame is still used for on-screen display and for
# the fingertip coordinates, since MediaPipe returns normalized [0,1]
# coordinates that are resolution-independent). Inference time scales
# roughly with pixel count, so processing at a smaller width is one of
# the highest-leverage latency fixes available without touching the
# model itself.
PROCESS_WIDTH = int(os.environ.get("VM_PROCESS_WIDTH", "640"))

# Per-action-type cooldown ("debounce"): the previous implementation
# shared one `click_cooldown` across left-click and right-click, which
# under-covers other discrete actions. This makes the cooldown explicit
# per action, so tuning one action's bounce doesn't silently change
# another's.
ACTION_COOLDOWN_S = {
    "left_click": 0.35,
    "double_click": 0.35,
    "right_click": 0.30,
    "drag_toggle": 0.30,
}

# Require an authenticated admin before the engine will start acting on
# the local machine. This is off only if VM_REQUIRE_AUTH=0 is explicitly
# set (e.g. for a developer running unit tests with no TTY) - default is
# secure, per the hospital/industrial deployment recommendation.
REQUIRE_CONSOLE_AUTH = os.environ.get("VM_REQUIRE_AUTH", "1") != "0"

# The Flask dashboard has already authenticated the admin (login_required)
# before it launches this process, and passes a per-launch random token in
# this environment variable. A launch that carries the token skips the
# *console* prompt (which nobody can answer in a background process - that
# prompt was why the camera and microphone never started after login).
# Running `python virtual_mouse.py` by hand carries no token and still gets
# the console login. The token is removed from the environment immediately
# so applications launched by voice commands never inherit it, and it is
# never printed or logged.
LAUNCH_TOKEN = os.environ.pop("VM_DASHBOARD_LAUNCH_TOKEN", "")
LAUNCHED_BY_DASHBOARD = len(LAUNCH_TOKEN) >= 32

# Set by Flask's "STOP" message on stdin, by SIGTERM/Ctrl+C, or by EOF on
# stdin (Flask gone); the main loop and the voice engine both watch it.
STOP_EVENT = threading.Event()

# Camera
CAMERA_INDEX = int(os.environ.get("VM_CAMERA_INDEX", "0"))
CAMERA_BACKEND = os.environ.get("VM_CAMERA_BACKEND", "auto").lower()   # auto | dshow | msmf
CAMERA_OPEN_TIMEOUT = float(os.environ.get("VM_CAMERA_OPEN_TIMEOUT", "10"))
PREVIEW_WIDTH = int(os.environ.get("VM_PREVIEW_WIDTH", "800"))
TELEMETRY_INTERVAL_S = 0.05

# MediaPipe (defaults are the values the project always used)
DETECTION_CONFIDENCE = float(os.environ.get("VM_DET_CONF", "0.7"))
TRACKING_CONFIDENCE = float(os.environ.get("VM_TRACK_CONF", "0.7"))

# Gesture stability
CURSOR_DEADZONE_PX = float(os.environ.get("VM_DEADZONE_PX", "3"))
SCROLL_DEADZONE = float(os.environ.get("VM_SCROLL_DEADZONE", "0.06"))
PINCH_RELEASE_FACTOR = float(os.environ.get("VM_PINCH_RELEASE", "1.35"))
DRAG_RELEASE_FRAMES = int(os.environ.get("VM_DRAG_RELEASE_FRAMES", "3"))
DOUBLE_CLICK_WINDOW_S = float(os.environ.get("VM_DOUBLE_CLICK_WINDOW", "0.8"))
ANCHOR_MAX_AGE_S = 1.5

# Voice
VOICE_GRAMMAR = os.environ.get("VM_VOICE_GRAMMAR", "1") != "0"
VOICE_MIN_CONF = float(os.environ.get("VM_VOICE_MIN_CONF", "0.5"))
VOICE_MIC_INDEX = os.environ.get("VM_MIC_INDEX", "").strip()


class FrameGrabber:
    """Reads camera frames on a dedicated thread and always exposes only
    the *latest* one to the main loop.

    Why this matters for latency: cv2.VideoCapture.read() blocks until
    the driver hands back a frame, and on many USB webcams the driver
    buffers a few frames internally. If the main loop calls read()
    directly, any processing slower than the camera's frame interval
    causes the backlog to grow, and every subsequent read() returns an
    increasingly *stale* buffered frame instead of the current one -
    perceived as rising end-to-end latency even though the reported FPS
    looks fine. Reading continuously on its own thread and always
    discarding all but the newest frame keeps the main loop's input as
    close to "right now" as the camera can provide - at the cost of
    dropping frames the main loop wouldn't have gotten to in time anyway,
    never of reprocessing a stale one.

    Implementation note (found by testing, not assumed): cv2.VideoCapture
    must be *opened and read from the same thread* - some OpenCV/FFmpeg
    backend combinations silently return ok=False forever if the capture
    object is constructed on one thread and .read() is called from
    another, with no exception raised to explain why. So the capture is
    both created and read entirely inside `_reader_loop`; the main
    thread only ever touches the shared latest-frame buffer below.
    """

    def __init__(self, src=0, width=1280, height=720):
        self._src = src
        self._width = width
        self._height = height

        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_ok = False
        self._stopped = False

        self._cap = None
        self._opened_ok = False
        self._opened_event = threading.Event()

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)

    def isOpened(self):
        return self._opened_ok

    def start(self, open_timeout=None):
        self._thread.start()
        # Block briefly until the capture device has actually been
        # opened (or failed) inside the reader thread, so callers can
        # check isOpened() immediately after start() the way the
        # original synchronous cv2.VideoCapture(0) allowed.
        self._opened_event.wait(
            timeout=CAMERA_OPEN_TIMEOUT if open_timeout is None else open_timeout
        )
        return self

    def _reader_loop(self):
        backend = {
            "dshow": getattr(cv2, "CAP_DSHOW", None),
            "msmf": getattr(cv2, "CAP_MSMF", None),
        }.get(CAMERA_BACKEND)

        try:
            cap = cv2.VideoCapture(self._src, backend) if backend else cv2.VideoCapture(self._src)
        except Exception:
            cap = cv2.VideoCapture(self._src)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        # Ask the driver for the smallest internal buffer it supports;
        # not all backends honor this, which is exactly why discarding
        # stale frames below is still needed as the real fix.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self._cap = cap
        self._opened_ok = cap.isOpened()
        self._opened_event.set()

        if not self._opened_ok:
            return            # nothing to read; do not spin on a dead device

        while not self._stopped:
            ok, frame = cap.read()
            with self._lock:
                self._latest_ok = ok
                self._latest_frame = frame
            if not ok:
                # Camera briefly unavailable (e.g. another app grabbed
                # it), or end of a file source; back off slightly
                # instead of spinning the CPU.
                time.sleep(0.05)

    def read(self):
        with self._lock:
            if self._latest_frame is None:
                return False, None
            return self._latest_ok, self._latest_frame.copy()

    def release(self):
        self._stopped = True
        self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()

try:
    import vosk
    VOSK_AVAILABLE = True
except ImportError:
    VOSK_AVAILABLE = False

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False


# -------------------------------------------------
# PYAutoGUI
# -------------------------------------------------

pyautogui.FAILSAFE = False

# pyautogui sleeps PAUSE seconds (default 0.1 s) after EVERY call - and every
# call here runs while holding action_lock, inside the frame loop. That capped
# the tracking loop near 10 FPS whenever the cursor moved and delayed every
# click/scroll/hotkey by 100 ms. The project never relied on that pause.
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()


# -------------------------------------------------
# FILE PATH
# -------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

COMMAND_DATASET_PATH = os.path.join(
    BASE_DIR,
    "commands.json"
)

CALIBRATION_PATH = os.path.join(
    BASE_DIR,
    "calibration.json"
)

# Small Vosk model (~40MB), downloaded separately by the user.
# https://alphacephei.com/vosk/models -> vosk-model-small-en-us-0.15
VOSK_MODEL_PATH = os.environ.get(
    "VOSK_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "vosk-model-small-en-us-0.15")
)

# Only used if explicitly enabled - offline is the default per privacy requirement.
ALLOW_CLOUD_VOICE_FALLBACK = os.environ.get(
    "ALLOW_CLOUD_VOICE_FALLBACK", "0"
) == "1"

# When run headless (spawned by the Flask dashboard on a machine with no
# attached display), skip cv2.imshow/waitKey entirely and rely on the
# browser video feed instead. Local/manual runs keep the native window by
# default so nothing existing breaks.
HEADLESS = os.environ.get("HEADLESS", "0") == "1"

STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
LIVE_FRAME_PATH = os.path.join(STATIC_DIR, "live_frame.jpg")
_LIVE_FRAME_TMP_PATH = LIVE_FRAME_PATH + ".tmp"


def publish_frame(frame):
    """Write the annotated frame to disk (atomically) so the Flask
    dashboard can serve it as a live MJPEG stream. The frame is scaled down
    to PREVIEW_WIDTH first (the browser preview does not need 1280x720).
    Runs on the publisher thread; failures here must never interrupt the
    gesture loop."""

    try:
        h, w = frame.shape[:2]
        if 0 < PREVIEW_WIDTH < w:
            frame = cv2.resize(
                frame, (PREVIEW_WIDTH, int(h * PREVIEW_WIDTH / float(w))),
                interpolation=cv2.INTER_AREA
            )
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
        )
        if not ok:
            return
        with open(_LIVE_FRAME_TMP_PATH, "wb") as f:
            f.write(buf.tobytes())
        os.replace(_LIVE_FRAME_TMP_PATH, LIVE_FRAME_PATH)
    except Exception:
        pass


class _FramePublisher:
    """Encodes/writes the preview JPEG on its own thread so the tracking
    loop never waits for JPEG compression or disk I/O. Only the newest frame
    is kept; older ones are dropped."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._event = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="frame-publisher", daemon=True)
        self._thread.start()

    def submit(self, frame):
        with self._lock:
            self._frame = frame
        self._event.set()

    def _run(self):
        while not self._stop:
            self._event.wait(0.5)
            self._event.clear()
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is not None:
                publish_frame(frame)

    def close(self):
        self._stop = True
        self._event.set()


publisher = _FramePublisher()


# -------------------------------------------------
# ACTION LOCK (gesture + voice threads both call pyautogui)
# -------------------------------------------------
# Both the gesture loop (main thread) and the voice assistant (background
# thread) can issue mouse/keyboard events. Without serialization, a voice
# command ("scroll down") and a gesture-driven scroll can interleave and
# fight each other. Every pyautogui call in this file goes through this lock.
action_lock = threading.Lock()


def safe_action(fn, *args, **kwargs):
    """Run a pyautogui (or other OS-level) action under the shared lock so
    the gesture thread and the voice thread never dispatch input events at
    the same instant."""
    with action_lock:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            print(f"[ACTION] error: {e}", flush=True)


# Every gesture-triggered and voice-triggered system action (mouse,
# keyboard, window/app, browser, volume/brightness/lock/screenshot) is
# dispatched through this single Controller instance, sharing the same
# action_lock, so gesture and voice control can never issue conflicting
# input events regardless of which subsystem they come from.
controller = Controller(
    action_lock=action_lock,
    logger=lambda msg: print(msg, flush=True)
)


# -------------------------------------------------
# CALIBRATION
# -------------------------------------------------

DEFAULT_CALIBRATION = {
    "roi_left": 0.10,
    "roi_right": 0.90,
    "roi_top": 0.10,
    "roi_bottom": 0.90,
    # thumb-index distance / palm-size ratio below which a pinch counts
    # as a click. Palm-size normalization makes this work regardless of
    # how far the user's hand is from the camera.
    "click_ratio": 0.35,
    "drag_ratio": 0.35
}


def load_calibration():
    if os.path.exists(CALIBRATION_PATH):
        try:
            with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            merged = dict(DEFAULT_CALIBRATION)
            merged.update(data)
            print(f"[CALIBRATION] Loaded from {CALIBRATION_PATH}", flush=True)
            return merged
        except Exception as e:
            print(f"[CALIBRATION] Failed to load, using defaults: {e}", flush=True)
    return dict(DEFAULT_CALIBRATION)


def save_calibration(cfg):
    try:
        with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        print(f"[CALIBRATION] Saved to {CALIBRATION_PATH}", flush=True)
    except Exception as e:
        print(f"[CALIBRATION] Save failed: {e}", flush=True)


CALIBRATION = load_calibration()


# -------------------------------------------------
# LEARNED GESTURE CLASSIFIER (optional)
# -------------------------------------------------
#
# Auto-detected, opt-in: if model/gesture_svm.joblib exists (produced by
# collect_gesture_data.py + train_model.py on the user's own webcam
# samples), it is used as the gesture classifier instead of the
# rule-based one below. If it's absent, behavior is exactly the
# rule-based system - nothing about existing behavior changes unless the
# user has actually trained a model.
#
# The bundled dataset/preprocessed_dataset images cannot be used to train
# this: they are stylized skeleton renders, not photos, and MediaPipe
# detects 0 hands in them. See README "Training the gesture SVM" for why,
# and use collect_gesture_data.py to gather real, correctly-labeled data
# instead.

GESTURE_MODEL_PATH = os.path.join(BASE_DIR, "model", "gesture_svm.joblib")

# Below this predicted-class probability, fall back to the rule-based
# classifier for that frame instead of trusting an unsure SVM output.
ML_CONFIDENCE_THRESHOLD = float(os.environ.get("ML_CONFIDENCE_THRESHOLD", "0.6"))

_gesture_model = None
_gesture_model_load_attempted = False


def get_gesture_model():
    global _gesture_model, _gesture_model_load_attempted

    if _gesture_model is not None or _gesture_model_load_attempted:
        return _gesture_model

    _gesture_model_load_attempted = True

    if not JOBLIB_AVAILABLE:
        return None

    if not os.path.exists(GESTURE_MODEL_PATH):
        print(
            f"[GESTURE] No trained model at {GESTURE_MODEL_PATH} - using "
            "the rule-based classifier. Run collect_gesture_data.py then "
            "train_model.py to train one.",
            flush=True
        )
        return None

    try:
        _gesture_model = joblib.load(GESTURE_MODEL_PATH)
        print(f"[GESTURE] Loaded trained model from {GESTURE_MODEL_PATH}", flush=True)
    except Exception as e:
        print(f"[GESTURE] Failed to load model, using rule-based: {e}", flush=True)
        _gesture_model = None

    return _gesture_model


def classify_gesture_ml(lm, model):
    """Classify using the trained SVM. Feature layout must match
    collect_gesture_data.py / extract_landmarks.py: 21 landmarks x
    (x, y, z), in MediaPipe's normalized coordinates."""

    feats = []
    for pt in lm:
        feats.extend([pt.x, pt.y, pt.z])

    pred = model.predict([feats])[0]

    conf = 0.75  # sane default if the model has no predict_proba

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba([feats])[0]
            classes = list(model.classes_)
            conf = float(proba[classes.index(pred)])
        except Exception:
            pass

    return (str(pred), conf)


# -------------------------------------------------
# KALMAN FILTER
# -------------------------------------------------

class KalmanFilter1D:

    def __init__(
        self,
        process_noise=1e-4,
        measurement_noise=1e-2
    ):

        self.Q = process_noise
        self.R = measurement_noise

        self.P = 1.0
        self.x = 0.0
        self.K = 0.0

    def update(self, measurement, velocity_scale=1.0):
        """velocity_scale > 1 loosens the filter (more responsive, less
        smoothing) when the hand is moving fast; < 1 tightens it (more
        precise, more smoothing) when the hand is nearly still. This is
        the adaptive-sensitivity mechanism: fast, coarse motion should
        feel snappy, slow fine motion should feel stable."""

        effective_R = self.R / max(velocity_scale, 1e-3)

        self.P += self.Q

        self.K = self.P / (
            self.P + effective_R
        )

        self.x += self.K * (
            measurement - self.x
        )

        self.P *= (
            1 - self.K
        )

        return self.x

    def reset(self, value):
        """Re-seed at `value` (used when a hand is re-acquired)."""
        self.x = float(value)
        self.P = 1.0
        self.K = 0.0


# -------------------------------------------------
# GESTURE STABILIZER
# -------------------------------------------------
#
# Research gap addressed: single-frame rule-based classifiers (the common
# pattern in existing virtual-mouse literature) flicker between adjacent
# gestures near decision boundaries, causing false activations. This class
# adds two independent layers on top of the raw per-frame classification:
#   1. Majority-vote smoothing over a short window (temporal validation).
#   2. A minimum "hold" requirement before a *discrete* action (click,
#      double-click, drag-start) is allowed to fire, separate from the
#      continuous gestures (move/scroll) which should stay responsive.
# This is standard engineering hardening, not a novel algorithm; the
# improvement is measurable via false-activation rate but only on real
# hardware/user data, which this environment cannot generate.

class GestureStabilizer:
    """Majority vote over a short window, with these stability rules:

    * Low-confidence frames do not vote.
    * When no gesture has a majority the PREVIOUS stable gesture is held.
      (Before, the raw per-frame label was used in that case, so a single
      flickering frame could change the mode - for example ending a drag.)
    * The held gesture is dropped only after MAX_STALE consecutive frames
      without a valid vote, so an unclassifiable pose cannot keep an old
      gesture alive indefinitely.
    * discrete_ready() is true once the stable gesture has been held for
      `discrete_hold_frames` consecutive frames.
    """

    MAX_STALE = 8

    def __init__(self, window=6, min_confidence=0.55, discrete_hold_frames=3):

        self.history = collections.deque(
            maxlen=window
        )

        self.min_confidence = min_confidence
        self.discrete_hold_frames = discrete_hold_frames
        self.current = None
        self._discrete_run_len = 0
        self._stale = 0

    def update(self, gesture, confidence=1.0):

        if confidence >= self.min_confidence:
            self.history.append(gesture)
            self._stale = 0
        else:
            self._stale += 1
            if self._stale >= self.MAX_STALE:
                self.history.clear()
                self.current = None
                self._discrete_run_len = 0

        if not self.history:
            return self.current

        counts = collections.Counter(
            self.history
        )

        stable, freq = counts.most_common(1)[0]

        required = (
            len(self.history) // 2 + 1
        )

        if freq >= required:
            if stable == self.current:
                self._discrete_run_len += 1
            else:
                self.current = stable
                self._discrete_run_len = 1

        return self.current

    def discrete_ready(self):
        """True once the current stable gesture has been held long enough
        to safely trigger a one-shot action (click/double-click/drag)."""
        return self.current is not None and self._discrete_run_len >= self.discrete_hold_frames

    def reset(self):
        self.history.clear()
        self.current = None
        self._discrete_run_len = 0
        self._stale = 0


# -------------------------------------------------
# ROI
# -------------------------------------------------
# Loaded from calibration.json when present (see CALIBRATION above / the
# in-app 'c' calibration routine); falls back to sane defaults otherwise.

ROI_LEFT = CALIBRATION["roi_left"]
ROI_RIGHT = CALIBRATION["roi_right"]

ROI_TOP = CALIBRATION["roi_top"]
ROI_BOTTOM = CALIBRATION["roi_bottom"]


# -------------------------------------------------
# VOICE DATASET
# -------------------------------------------------

DEFAULT_VOICE_COMMANDS = {

    # ---- Mouse ----
    "LEFT_CLICK": ["left click"],
    "RIGHT_CLICK": ["right click"],
    "DOUBLE_CLICK": ["double click"],
    "SCROLL_UP": ["scroll up", "go up"],
    "SCROLL_DOWN": ["scroll down", "go down"],
    "DRAG": ["drag", "start drag"],
    "DROP": ["drop", "release", "end drag"],
    "MOUSE_BACK": ["go back", "navigate back"],
    "MOUSE_FORWARD": ["go forward", "navigate forward"],

    # ---- Applications ----
    "OPEN_CHROME": ["open chrome", "launch chrome"],
    "OPEN_VSCODE": ["open vs code", "open visual studio code", "open code editor"],
    "OPEN_NOTEPAD": ["open notepad"],
    "OPEN_CALCULATOR": ["open calculator"],
    "OPEN_FILE_EXPLORER": ["open file explorer", "open explorer"],
    "CLOSE_WINDOW": ["close window", "close application", "exit application"],
    "MINIMIZE": ["minimize", "minimise", "hide window"],
    "MAXIMIZE": ["maximize", "maximise"],

    # ---- Keyboard ----
    "COPY": ["copy", "copy that"],
    "PASTE": ["paste", "paste it"],
    "CUT": ["cut", "cut that"],
    "UNDO": ["undo", "undo that"],
    "REDO": ["redo", "redo that"],
    "SELECT_ALL": ["select all"],
    "ENTER": ["enter", "press enter"],
    "ESCAPE": ["escape", "press escape"],

    # ---- Browser ----
    "NEW_TAB": ["new tab"],
    "CLOSE_TAB": ["close tab", "remove tab"],
    "REFRESH": ["refresh", "reload page"],
    "NEXT_TAB": ["next tab"],
    "PREVIOUS_TAB": ["previous tab", "prior tab"],
    "ADDRESS_BAR": ["address bar", "go to address bar"],

    # ---- System ----
    "VOLUME_UP": ["volume up", "increase volume"],
    "VOLUME_DOWN": ["volume down", "decrease volume"],
    "MUTE": ["mute", "mute volume"],
    "SCREENSHOT": ["screenshot", "take screenshot"],
    "LOCK": ["lock", "lock screen", "lock computer"],
    "OPEN_SETTINGS": ["open settings"],
}


def load_voice_dataset():
    """Load command phrases from commands.json (if present) merged over
    the built-in defaults, so a partial/older commands.json can't
    silently drop keys the dispatch table still expects (this used to
    happen: commands.json fully replaced the dict, so any key missing
    from it - e.g. SCROLL_UP - caused a KeyError the first time a
    voice command fell through to that check)."""

    merged = dict(DEFAULT_VOICE_COMMANDS)

    if os.path.exists(COMMAND_DATASET_PATH):

        try:
            with open(COMMAND_DATASET_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            for key, phrases in loaded.items():
                merged[key] = phrases

        except Exception as e:
            print(f"[VOICE] Dataset error: {e}", flush=True)

    return merged


VOICE_COMMANDS = load_voice_dataset()


class DragState:
    """Single owner of the mouse button for drag & drop.

    Both the hand-gesture loop and the voice thread can start/stop a drag.
    The previous code kept the gesture loop's flag in a local variable and
    let it overwrite the dashboard's `dragging` value every frame, so a
    voice drag was invisible to the loop (and to the dashboard), and a
    "drop" command could not stop a gesture drag. Ownership now lives here:
    a drag can only be started if nobody holds one, a gesture can only
    release a drag it started, and the explicit voice "drop" releases any.
    The lock is only ever taken BEFORE action_lock, never inside it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.owner = None

    def active(self):
        return self.owner is not None

    def start(self, owner):
        with self._lock:
            if self.owner is not None:
                return True               # already dragging
            ok = controller.drag_start()
            if ok:
                self.owner = owner
            telemetry["dragging"] = self.owner is not None
            return ok

    def end(self, owner=None):
        with self._lock:
            if self.owner is None:
                return True
            if owner is not None and self.owner != owner:
                return False              # not yours to release
            ok = controller.drag_end()
            self.owner = None
            telemetry["dragging"] = False
            return ok


drag_state = DragState()


def _voice_drag_start():
    return drag_state.start("voice")


def _voice_drag_end():
    # The explicit voice "drop" releases whoever holds the button.
    return drag_state.end()


_stats_lock = threading.Lock()


def record_action(source, ok):
    """Count a completed action for the dashboard (source: gesture|voice)."""
    with _stats_lock:
        telemetry["gesture_actions" if source == "gesture" else "voice_actions"] += 1
        telemetry["actions_ok" if ok else "actions_failed"] += 1


# Table-driven voice dispatch: VOICE_COMMANDS key -> zero-arg callable.
# Replaces a long if/elif chain of raw pyautogui calls with a single
# lookup, and routes every action through the shared Controller (and
# therefore the shared action_lock) instead of duplicating hotkeys here.
VOICE_DISPATCH = {

    # Mouse
    "LEFT_CLICK": controller.left_click,
    "RIGHT_CLICK": controller.right_click,
    "DOUBLE_CLICK": controller.double_click,
    "SCROLL_UP": controller.scroll_up,
    "SCROLL_DOWN": controller.scroll_down,
    "DRAG": _voice_drag_start,
    "DROP": _voice_drag_end,
    "MOUSE_BACK": controller.mouse_back,
    "MOUSE_FORWARD": controller.mouse_forward,

    # Applications
    "OPEN_CHROME": lambda: controller.open_app("chrome"),
    "OPEN_VSCODE": lambda: controller.open_app("vscode"),
    "OPEN_NOTEPAD": lambda: controller.open_app("notepad"),
    "OPEN_CALCULATOR": lambda: controller.open_app("calculator"),
    "OPEN_FILE_EXPLORER": lambda: controller.open_app("file_explorer"),
    "CLOSE_WINDOW": controller.close_app,
    "MINIMIZE": controller.minimize,
    "MAXIMIZE": controller.maximize,

    # Keyboard
    "COPY": controller.copy,
    "PASTE": controller.paste,
    "CUT": controller.cut,
    "UNDO": controller.undo,
    "REDO": controller.redo,
    "SELECT_ALL": controller.select_all,
    "ENTER": controller.enter,
    "ESCAPE": controller.escape,

    # Browser
    "NEW_TAB": controller.new_tab,
    "CLOSE_TAB": controller.close_tab,
    "REFRESH": controller.refresh,
    "NEXT_TAB": controller.next_tab,
    "PREVIOUS_TAB": controller.previous_tab,
    "ADDRESS_BAR": controller.address_bar,

    # System
    "VOLUME_UP": controller.volume_up,
    "VOLUME_DOWN": controller.volume_down,
    "MUTE": controller.mute,
    "SCREENSHOT": controller.screenshot,
    "LOCK": controller.lock,
    "OPEN_SETTINGS": controller.open_settings,
}


def _voice_execute(key):
    """Run one voice command through the shared Controller (and therefore
    the shared action_lock). Returns True/False for success."""

    fn = VOICE_DISPATCH.get(key)
    if fn is None:
        return False

    result = fn()
    ok = True if result is None else bool(result)
    record_action("voice", ok)
    return ok


# -------------------------------------------------
# MEDIAPIPE
# -------------------------------------------------

mp_hands = mp.solutions.hands

hands_model = mp_hands.Hands(

    min_detection_confidence=DETECTION_CONFIDENCE,

    min_tracking_confidence=TRACKING_CONFIDENCE,

    max_num_hands=1,

    # Fastest landmark model by default; see MODEL_COMPLEXITY comment
    # above. This is the single biggest per-frame latency lever
    # MediaPipe exposes directly.
    model_complexity=MODEL_COMPLEXITY
)

mp_draw = (
    mp.solutions.drawing_utils
)


# -------------------------------------------------
# TELEMETRY
# -------------------------------------------------

telemetry = {

    "gesture": "idle",

    "fps": 0,

    "confidence": 0.0,

    "voice": "—",

    "cursor_x": 0,

    "cursor_y": 0,

    "latency_ms": 0.0,

    "latency_capture_ms": 0.0,

    "latency_inference_ms": 0.0,

    "voice_latency_ms": 0.0,

    "dragging": False,

    "asr_engine": "unavailable",

    "gesture_engine": "rule-based",

    # ---- component health, reported independently ----
    # camera_status: initializing | connected | processing | disconnected | error | stopped
    "camera_status": "initializing",
    "camera_error": "",
    "hand_detected": False,

    # mic_status:  checking | connected | listening | idle | unavailable | error | stopped
    # vosk_status: loading | loaded | ready | unavailable | error
    # (set by voice_engine.py)
    "mic_status": "checking",
    "vosk_status": "loading",
    "voice_error": "",
    "mic_level": 0.0,
    "voice_partial": "",
    "voice_seq": 0,
    "voice_command": "",
    "voice_ok": None,
    "voice_mode": "",
    "mic_device": "",
    "voice_unreachable": [],

    # ---- activity counters (completed actions only) ----
    "gesture_actions": 0,
    "voice_actions": 0,
    "actions_ok": 0,
    "actions_failed": 0
}


# -------------------------------------------------
# SEND TELEMETRY TO FLASK
# -------------------------------------------------

_print_lock = threading.Lock()
_last_telemetry_send = 0.0
voice_engine_instance = None


def _emit(line):
    # One write per line, under a lock, so lines from different threads can
    # never interleave and corrupt the JSON Flask parses.
    with _print_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def send_telemetry(force=False):
    """Print one TELEMETRY: line (rate limited to ~20 Hz unless forced)."""

    global _last_telemetry_send

    now = time.time()

    if not force and now - _last_telemetry_send < TELEMETRY_INTERVAL_S:
        return

    _last_telemetry_send = now

    payload = dict(telemetry)

    eng = voice_engine_instance
    payload["mic_levels"] = eng.drain_levels() if eng is not None else []

    _emit("TELEMETRY:" + json.dumps(payload, separators=(",", ":")))


def send_config():
    """One-off CONFIG: line describing the active settings (read-only view
    in the dashboard). Contains no credentials."""

    cfg = {
        "screen_w": SCREEN_W,
        "screen_h": SCREEN_H,
        "camera_index": CAMERA_INDEX,
        "camera_backend": CAMERA_BACKEND,
        "model_complexity": MODEL_COMPLEXITY,
        "process_width": PROCESS_WIDTH,
        "preview_width": PREVIEW_WIDTH,
        "detection_confidence": DETECTION_CONFIDENCE,
        "tracking_confidence": TRACKING_CONFIDENCE,
        "click_ratio": CALIBRATION["click_ratio"],
        "drag_ratio": CALIBRATION["drag_ratio"],
        "roi": [ROI_LEFT, ROI_RIGHT, ROI_TOP, ROI_BOTTOM],
        "cursor_deadzone_px": CURSOR_DEADZONE_PX,
        "action_cooldown_s": ACTION_COOLDOWN_S,
        "voice_grammar_enabled": VOICE_GRAMMAR,
        "voice_min_confidence": VOICE_MIN_CONF,
        "voice_cooldown_s": VOICE_COMMAND_COOLDOWN_S,
        "vosk_model": os.path.basename(VOSK_MODEL_PATH.rstrip("/\\")),
        "vosk_model_found": os.path.isdir(VOSK_MODEL_PATH),
        "mic_index": VOICE_MIC_INDEX or "default",
        "voice_commands": len(VOICE_DISPATCH),
        "headless": HEADLESS,
        "started_by": "dashboard" if LAUNCHED_BY_DASHBOARD else "console",
    }

    _emit("CONFIG:" + json.dumps(cfg, separators=(",", ":")))


# -------------------------------------------------
# VOICE ASSISTANT (offline, Vosk) - implemented in voice_engine.py
# -------------------------------------------------
#
# Pipeline: ONE persistent microphone stream -> ONE Vosk recognizer (grammar
# built from commands.json, free-form fallback) -> final results only ->
# whole-phrase matching -> Controller action under action_lock.
# See voice_engine.py for the reasoning behind each change. The Vosk model
# is loaded once per process, on the voice thread (so it never delays the
# camera), and nothing here runs on a Flask request.

# Minimum time between two dispatches of the *same* voice command.
VOICE_COMMAND_COOLDOWN_S = float(os.environ.get("VM_VOICE_COOLDOWN_S", "1.2"))


def start_voice_engine():
    """Start the voice thread exactly once per process."""

    global voice_engine_instance

    if voice_engine_instance is not None:
        return voice_engine_instance

    if ALLOW_CLOUD_VOICE_FALLBACK:
        print(
            "[VOICE] WARNING: ALLOW_CLOUD_VOICE_FALLBACK is no longer supported; "
            "voice recognition is always offline (Vosk).",
            flush=True
        )

    mic_index = int(VOICE_MIC_INDEX) if VOICE_MIC_INDEX.isdigit() else None

    engine = voice_engine.VoiceEngine(
        model_path=VOSK_MODEL_PATH,
        commands=VOICE_COMMANDS,
        execute=_voice_execute,
        telemetry=telemetry,
        log=lambda msg: _emit(msg),
        stop_event=STOP_EVENT,
        allowed_keys=set(VOICE_DISPATCH),
        use_grammar=VOICE_GRAMMAR,
        min_conf=VOICE_MIN_CONF,
        cooldown_s=VOICE_COMMAND_COOLDOWN_S,
        mic_index=mic_index
    )

    voice_engine_instance = engine.start()

    return voice_engine_instance


# -------------------------------------------------
# FINGER DETECTION
# -------------------------------------------------

def fingers_extended(lm):

    tips = [
        8,
        12,
        16,
        20
    ]

    pip = [
        6,
        10,
        14,
        18
    ]

    states = []

    for t, p in zip(
        tips,
        pip
    ):

        states.append(
            lm[t].y < lm[p].y
        )

    # Thumb
    thumb_up = (
        lm[4].x < lm[3].x
    )

    return [
        thumb_up,
        *states
    ]


# -------------------------------------------------
# GESTURE CLASSIFIER
# -------------------------------------------------
#
# Research gap addressed: a fixed pixel-distance pinch threshold (the
# original "< 35px" check) silently breaks the moment the user's hand is
# nearer to or farther from the camera, since the same physical pinch
# produces a different pixel distance at different depths. Normalizing by
# an in-frame measure of hand size (wrist-to-middle-MCP, landmarks 0 and 9)
# makes the threshold approximately depth- and resolution-invariant. This
# is a standard geometric-normalization technique in the gesture-mouse
# literature, not a new algorithm.
#
# Gesture-conflict-prevention note: rather than adding several new static
# hand shapes (which the literature associates with rising false-activation
# rates as the shape vocabulary grows), the two new gestures below are
# differentiated by *which two fingers* pinch (thumb-index vs thumb-middle)
# plus temporal/hold behavior handled in the caller, not by adding more
# visually-similar poses.

def hand_scale(lm, w, h):
    """Approximate in-frame palm size (wrist -> middle-finger MCP), used to
    normalize distance-based thresholds so they hold across depth/zoom."""

    x0 = lm[0].x * w
    y0 = lm[0].y * h

    x9 = lm[9].x * w
    y9 = lm[9].y * h

    return max(np.hypot(x9 - x0, y9 - y0), 1e-6)


def classify_gesture(
    lm,
    w,
    h,
    click_ratio=None,
    drag_ratio=None,
    prev=None
):

    click_ratio = click_ratio or CALIBRATION["click_ratio"]
    drag_ratio = drag_ratio or CALIBRATION["drag_ratio"]

    # Hysteresis: once a pinch is the active gesture it only ends when the
    # fingers move clearly apart, so a pinch sitting right on the threshold
    # cannot flicker between pinch and not-pinch from frame to frame.
    if prev == "right_click":
        click_ratio = click_ratio * PINCH_RELEASE_FACTOR
    elif prev == "drag":
        drag_ratio = drag_ratio * PINCH_RELEASE_FACTOR

    f = fingers_extended(lm)

    thumb, index, middle, ring, pinky = f

    scale = hand_scale(lm, w, h)

    x1 = lm[4].x * w
    y1 = lm[4].y * h

    x2 = lm[8].x * w
    y2 = lm[8].y * h

    x3 = lm[12].x * w
    y3 = lm[12].y * h

    thumb_index_dist = np.hypot(x2 - x1, y2 - y1) / scale
    thumb_middle_dist = np.hypot(x3 - x1, y3 - y1) / scale

    # -----------------------
    # DRAG (thumb + middle pinch, index still extended for pointing)
    # -----------------------
    # Checked before right-click so a thumb-middle pinch can't also be
    # mis-read as a thumb-index pinch when the fingers are close together.

    if thumb_middle_dist < drag_ratio and index:

        conf = float(np.clip(1.0 - thumb_middle_dist / drag_ratio, 0.5, 0.98))

        return ("drag", conf)

    # -----------------------
    # RIGHT CLICK (thumb + index pinch)
    # -----------------------

    if thumb_index_dist < click_ratio:

        conf = float(np.clip(1.0 - thumb_index_dist / click_ratio, 0.5, 0.98))

        return ("right_click", conf)

    # -----------------------
    # LEFT CLICK
    # -----------------------

    all_up = (
        index
        and middle
        and ring
        and pinky
    )

    if all_up:

        return (
            "left_click",
            0.95
        )

    # -----------------------
    # SCROLL
    # -----------------------

    if (
        index
        and middle
        and not ring
        and not pinky
    ):

        return (
            "scroll",
            0.90
        )

    # -----------------------
    # MOVE
    # -----------------------

    if (
        index
        and not middle
        and not ring
        and not pinky
    ):

        return (
            "move",
            0.95
        )

    # -----------------------
    # IDLE
    # -----------------------

    if (
        not index
        and not middle
        and not ring
        and not pinky
    ):

        return (
            "idle",
            1.0
        )

    return (
        "unknown",
        0.5
    )


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def _console_admin_gate():
    """Require a valid admin login at the console before the engine is
    allowed to touch the mouse/keyboard/microphone. This is the
    standalone-script equivalent of the dashboard's @login_required: a
    hospital or industrial deployment should not let anyone who can run
    `python virtual_mouse.py` immediately take over the input devices.
    Set VM_REQUIRE_AUTH=0 to skip this (e.g. automated/headless dev
    testing) - off only via an explicit, documented opt-out, never the
    silent default."""

    if LAUNCHED_BY_DASHBOARD:
        print(
            "[AUTH] Started by an authenticated dashboard session; "
            "console login not required.",
            flush=True
        )
        return True

    if not REQUIRE_CONSOLE_AUTH:
        print("[AUTH] VM_REQUIRE_AUTH=0 - skipping admin login (development mode).", flush=True)
        return True

    if not auth.is_configured():
        print(
            "[AUTH] No admin account is configured. Run:\n"
            "       python auth.py --set-admin\n"
            "       before starting the engine.",
            flush=True
        )
        return False

    if not sys.stdin or not sys.stdin.isatty():
        print(
            "[AUTH] ERROR: console login needed but there is no terminal. "
            "Start the engine from the dashboard after logging in, or run "
            "this script in a terminal.",
            flush=True
        )
        return False

    for attempt in range(3):
        username = input("Admin username: ").strip()
        password = getpass.getpass("Admin password: ")
        if auth.verify(username, password, source="console"):
            print(f"[AUTH] Welcome, {username}. Engine starting.", flush=True)
            return True
        print(f"[AUTH] Invalid credentials ({2 - attempt} attempt(s) remaining).", flush=True)

    print("[AUTH] Too many failed attempts. Exiting.", flush=True)
    return False


def _install_signal_handlers():
    """SIGTERM / Ctrl+C / Ctrl+Break request a clean shutdown (release the
    mouse button, camera and microphone) instead of killing the process."""

    def handler(signum, frame):
        STOP_EVENT.set()

    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, handler)
        except Exception:
            pass


def _start_stdin_watcher():
    """Dashboard-launched mode only. Flask writes 'STOP' to our stdin to
    request a clean shutdown (Windows' Process.terminate() is a hard kill
    that would skip every cleanup step). End-of-file means Flask itself has
    gone away, so the engine must not keep controlling the mouse as an
    orphan."""

    def run():
        try:
            for line in sys.stdin:
                if line.strip().upper() == "STOP":
                    break
        except Exception:
            pass
        STOP_EVENT.set()

    threading.Thread(target=run, name="stdin-watcher", daemon=True).start()


def _shutdown(cap=None):
    """Release every resource. Safe to call more than once."""

    try:
        drag_state.end()               # never leave the mouse button held down
    except Exception:
        pass

    eng = voice_engine_instance
    if eng is not None:
        eng.stop(timeout=3.0)          # closes the microphone stream

    if cap is not None:
        cap.release()

    try:
        publisher.close()
    except Exception:
        pass

    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

    try:
        hands_model.close()
    except Exception:
        pass

    telemetry["camera_status"] = "stopped"
    telemetry["hand_detected"] = False
    send_telemetry(force=True)

    print("[SYSTEM] Virtual mouse stopped.", flush=True)


def _camera_error_message():
    return (
        f"Camera index {CAMERA_INDEX} could not be opened. Close other apps that "
        "use the webcam (Zoom, Teams, Camera app), check Windows Settings > "
        "Privacy > Camera, or try VM_CAMERA_INDEX=1 / VM_CAMERA_BACKEND=dshow."
    )


def main():

    print(
        "[SYSTEM] Starting AI Virtual Mouse...",
        flush=True
    )

    if not _console_admin_gate():
        return 2

    _install_signal_handlers()

    if LAUNCHED_BY_DASHBOARD:
        _start_stdin_watcher()

    try:
        os.remove(LIVE_FRAME_PATH)      # never show a frame from a previous run
    except OSError:
        pass

    send_config()

    telemetry["gesture_engine"] = (
        "svm-trained" if get_gesture_model() is not None else "rule-based"
    )

    telemetry["camera_status"] = "initializing"
    send_telemetry(force=True)

    # Voice runs on its own thread with its own microphone stream (see
    # voice_engine.py) and reports its own status, so a camera failure never
    # disables voice control and vice versa.
    start_voice_engine()

    # Camera: threaded grabber (see FrameGrabber above) so a slow
    # processing frame never causes the next read() to return an
    # increasingly stale buffered frame.
    cap = FrameGrabber(CAMERA_INDEX, width=1280, height=720).start()

    if not cap.isOpened():

        msg = _camera_error_message()
        telemetry["camera_status"] = "error"
        telemetry["camera_error"] = msg
        print(f"[ERROR] {msg}", flush=True)
        print("[ERROR] Hand tracking is unavailable; voice control stays active. "
              "Press Stop, fix the camera and press Start again.", flush=True)
        send_telemetry(force=True)

        try:
            while not STOP_EVENT.is_set():
                send_telemetry(force=True)
                STOP_EVENT.wait(0.25)
        finally:
            _shutdown(cap)

        return 0

    telemetry["camera_status"] = "connected"
    telemetry["camera_error"] = ""
    print("[CAMERA] Camera opened.", flush=True)
    send_telemetry(force=True)

    # Kalman filters
    kf_x = KalmanFilter1D(
        process_noise=5e-4,
        measurement_noise=0.01
    )

    kf_y = KalmanFilter1D(
        process_noise=5e-4,
        measurement_noise=0.01
    )

    stabilizer = GestureStabilizer(
        window=6,
        min_confidence=0.55,
        discrete_hold_frames=3
    )

    # Each discrete action has its own cooldown (ACTION_COOLDOWN_S).
    # Cooldown alone is NOT enough to stop repeats: a hand held in the same
    # pose for a second used to fire a click every cooldown period. Discrete
    # actions are therefore edge-triggered - they fire once when a pose is
    # confirmed and re-arm only after the stable gesture changes.
    last_action_time = {key: 0.0 for key in ACTION_COOLDOWN_S}
    pose = {"label": None, "fired": False}

    pending_click_time = None

    prev_time = time.time()
    fps_ema = 0.0

    last_scroll_time = 0

    # Cursor velocity, for adaptive sensitivity (see KalmanFilter1D.update).
    prev_smooth_x, prev_smooth_y = None, None
    prev_move_time = time.time()
    reseed_filters = True

    # Last position where the pointer was clearly in "move" pose. Clicks use
    # it so a click lands where the user aimed, not where the fingertip
    # drifted while the hand changed shape.
    anchor_xy = None
    anchor_time = 0.0

    # Last position actually sent to the OS (for the dead zone).
    last_cmd_xy = None

    def move_cursor(x, y):
        nonlocal last_cmd_xy
        if (
            last_cmd_xy is not None
            and abs(x - last_cmd_xy[0]) < CURSOR_DEADZONE_PX
            and abs(y - last_cmd_xy[1]) < CURSOR_DEADZONE_PX
        ):
            return
        safe_action(pyautogui.moveTo, x, y, duration=0)
        last_cmd_xy = (x, y)

    drag_release_streak = 0

    # Error-recovery: tolerate a few consecutive frames with no detected
    # hand before treating the hand as actually gone.
    HAND_LOST_GRACE_FRAMES = 8
    hand_lost_streak = 0
    hand_present = False

    # Camera outage handling is time based: Windows webcams can take a few
    # seconds to deliver the first frame, so the limit before the first frame
    # is longer than the limit once frames have been flowing.
    camera_miss_streak = 0
    last_frame_ok_time = time.time()
    got_first_frame = False

    # Calibration mode: press 'c' to record 3s of index-fingertip
    # positions and derive a personalized ROI + click ratio.
    calibrating = False
    calib_samples = []
    calib_start_time = None
    CALIB_DURATION = 3.0

    roi_left, roi_right = ROI_LEFT, ROI_RIGHT
    roi_top, roi_bottom = ROI_TOP, ROI_BOTTOM
    click_ratio = CALIBRATION["click_ratio"]
    drag_ratio = CALIBRATION["drag_ratio"]

    last_frame_publish_time = 0.0

    exit_code = 0

    try:

        while not STOP_EVENT.is_set():

            frame_start_time = time.time()

            capture_t0 = time.time()
            ret, frame = cap.read()
            telemetry["latency_capture_ms"] = (time.time() - capture_t0) * 1000.0

            if not ret:

                camera_miss_streak += 1

                waited = time.time() - last_frame_ok_time
                limit = 4.0 if got_first_frame else 12.0

                if camera_miss_streak == 15 and got_first_frame:
                    telemetry["camera_status"] = "disconnected"
                    print("[WARNING] Camera frames stopped arriving; waiting for the camera.", flush=True)
                    send_telemetry(force=True)

                if waited >= limit:
                    msg = ("The camera stopped delivering frames." if got_first_frame
                           else "The camera opened but never delivered a frame.")
                    telemetry["camera_status"] = "error"
                    telemetry["camera_error"] = msg
                    print(f"[ERROR] {msg} Stopping.", flush=True)
                    send_telemetry(force=True)
                    exit_code = 3
                    break

                time.sleep(1.0 / 60)
                continue

            camera_miss_streak = 0
            last_frame_ok_time = time.time()
            got_first_frame = True

            if telemetry["camera_status"] != "processing":
                telemetry["camera_status"] = "processing"
                telemetry["camera_error"] = ""
                print("[CAMERA] Receiving frames; hand tracking active.", flush=True)
                send_telemetry(force=True)

            # Mirror camera
            frame = cv2.flip(
                frame,
                1
            )

            h, w, _ = frame.shape

            # -----------------------------
            # ROI
            # -----------------------------

            rx1 = int(roi_left * w)
            rx2 = int(roi_right * w)
            ry1 = int(roi_top * h)
            ry2 = int(roi_bottom * h)

            cv2.rectangle(
                frame,
                (rx1, ry1),
                (rx2, ry2),
                (0, 255, 100),
                1
            )

            # -----------------------------
            # MEDIAPIPE (inference on a downscaled copy; normalised
            # landmarks are resolution independent)
            # -----------------------------

            if 0 < PROCESS_WIDTH < w:
                scale = PROCESS_WIDTH / float(w)
                proc_frame = cv2.resize(
                    frame,
                    (PROCESS_WIDTH, int(h * scale)),
                    interpolation=cv2.INTER_LINEAR
                )
            else:
                proc_frame = frame

            rgb = cv2.cvtColor(
                proc_frame,
                cv2.COLOR_BGR2RGB
            )

            rgb.flags.writeable = False

            inference_t0 = time.time()

            result = hands_model.process(
                rgb
            )

            telemetry["latency_inference_ms"] = (time.time() - inference_t0) * 1000.0

            rgb.flags.writeable = True

            gesture_label = "idle"
            raw_gesture = "idle"

            confidence = 0.0

            hand_found = bool(result.multi_hand_landmarks)

            # -----------------------------
            # HAND FOUND
            # -----------------------------

            if hand_found:

                if not hand_present:
                    # (Re)acquired after the hand was really gone: restart the
                    # smoothing at the new position instead of gliding across
                    # the screen from wherever the hand was last seen.
                    reseed_filters = True
                hand_present = True
                hand_lost_streak = 0

                hand = result.multi_hand_landmarks[0]

                lm = hand.landmark

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

                # ---- Calibration sample collection ----
                if calibrating:

                    calib_samples.append(
                        (lm[8].x, lm[8].y)
                    )

                    elapsed = time.time() - calib_start_time

                    cv2.putText(
                        frame,
                        f"CALIBRATING... move to your comfortable "
                        f"pointing range ({CALIB_DURATION - elapsed:.1f}s)",
                        (10, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 200, 255),
                        2
                    )

                    if elapsed >= CALIB_DURATION and len(calib_samples) >= 10:

                        xs = [p[0] for p in calib_samples]
                        ys = [p[1] for p in calib_samples]

                        margin = 0.03

                        roi_left = max(0.0, min(xs) - margin)
                        roi_right = min(1.0, max(xs) + margin)
                        roi_top = max(0.0, min(ys) - margin)
                        roi_bottom = min(1.0, max(ys) + margin)

                        new_cfg = {
                            "roi_left": roi_left,
                            "roi_right": roi_right,
                            "roi_top": roi_top,
                            "roi_bottom": roi_bottom,
                            "click_ratio": click_ratio,
                            "drag_ratio": drag_ratio
                        }

                        save_calibration(new_cfg)

                        calibrating = False
                        calib_samples = []

                # Classify: learned SVM if trained (with a confidence gate
                # that falls back to the rule-based classifier), otherwise
                # the rule-based classifier. The previous stable gesture is
                # passed in so pinch thresholds have hysteresis.
                gesture_model = get_gesture_model()

                rule_gesture, rule_confidence = classify_gesture(
                    lm, w, h,
                    click_ratio=click_ratio,
                    drag_ratio=drag_ratio,
                    prev=stabilizer.current
                )

                if gesture_model is not None:

                    ml_gesture, ml_confidence = classify_gesture_ml(lm, gesture_model)

                    if ml_confidence >= ML_CONFIDENCE_THRESHOLD:
                        raw_gesture, confidence = ml_gesture, ml_confidence
                    else:
                        raw_gesture, confidence = rule_gesture, rule_confidence

                else:
                    raw_gesture, confidence = rule_gesture, rule_confidence

                stable_gesture = (
                    stabilizer.update(
                        raw_gesture,
                        confidence
                    )
                )

                gesture_label = (
                    stable_gesture
                    or raw_gesture
                )

                # -----------------------------
                # CURSOR MAPPING
                # -----------------------------

                ix_raw = np.clip(
                    np.interp(lm[8].x, [roi_left, roi_right], [0, 1]), 0, 1
                )

                iy_raw = np.clip(
                    np.interp(lm[8].y, [roi_top, roi_bottom], [0, 1]), 0, 1
                )

                target_x = ix_raw * SCREEN_W
                target_y = iy_raw * SCREEN_H

                if reseed_filters:
                    kf_x.reset(target_x)
                    kf_y.reset(target_y)
                    prev_smooth_x, prev_smooth_y = None, None
                    reseed_filters = False

                # Adaptive sensitivity: loosen the Kalman filter for fast
                # sweeps, keep it tight for slow precise motion.
                move_now = time.time()
                dt = max(move_now - prev_move_time, 1e-3)

                if prev_smooth_x is not None:
                    raw_velocity = np.hypot(
                        target_x - prev_smooth_x,
                        target_y - prev_smooth_y
                    ) / dt
                else:
                    raw_velocity = 0.0

                velocity_scale = float(
                    np.clip(1.0 + raw_velocity / 800.0, 1.0, 4.0)
                )

                smooth_x = kf_x.update(target_x, velocity_scale)
                smooth_y = kf_y.update(target_y, velocity_scale)

                smooth_x = int(np.clip(smooth_x, 0, SCREEN_W - 1))
                smooth_y = int(np.clip(smooth_y, 0, SCREEN_H - 1))

                prev_smooth_x, prev_smooth_y = smooth_x, smooth_y
                prev_move_time = move_now

                telemetry["cursor_x"] = smooth_x
                telemetry["cursor_y"] = smooth_y

                now = time.time()

                # A new stable gesture re-arms the one-shot actions.
                if gesture_label != pose["label"]:
                    pose = {"label": gesture_label, "fired": False}

                if raw_gesture == "move" and gesture_label == "move":
                    anchor_xy = (smooth_x, smooth_y)
                    anchor_time = now

                def aim_point():
                    if anchor_xy is not None and now - anchor_time <= ANCHOR_MAX_AGE_S:
                        return anchor_xy
                    return (smooth_x, smooth_y)

                # -----------------------------
                # DRAG (thumb + middle pinch, index extended)
                # -----------------------------
                # Ownership lives in drag_state so a voice "drag"/"drop" and
                # the gesture can never fight over the mouse button, and the
                # dashboard's DRAGGING flag stays correct for both.

                if gesture_label == "drag":

                    drag_release_streak = 0

                    move_cursor(smooth_x, smooth_y)

                    if (
                        drag_state.owner is None
                        and stabilizer.discrete_ready()
                        and now - last_action_time["drag_toggle"] > ACTION_COOLDOWN_S["drag_toggle"]
                    ):
                        ok = drag_state.start("gesture")
                        record_action("gesture", ok)
                        last_action_time["drag_toggle"] = now

                elif drag_state.owner == "gesture":

                    # Release needs a few consecutive non-drag frames so one
                    # flickered frame cannot drop what is being dragged.
                    drag_release_streak += 1

                    if drag_release_streak >= DRAG_RELEASE_FRAMES:
                        ok = drag_state.end("gesture")
                        record_action("gesture", ok)
                        last_action_time["drag_toggle"] = now
                        drag_release_streak = 0

                else:
                    drag_release_streak = 0

                # -----------------------------
                # MOVE
                # -----------------------------

                if gesture_label == "move":

                    # Follow the fingertip only while the raw pose is still a
                    # pointer; during a transition to another pose the cursor
                    # holds still instead of drifting off the target.
                    if raw_gesture in ("move", "unknown"):
                        move_cursor(smooth_x, smooth_y)

                # -----------------------------
                # LEFT CLICK / DOUBLE CLICK
                # -----------------------------

                elif gesture_label == "left_click":

                    is_double = (
                        pending_click_time is not None
                        and now - pending_click_time <= DOUBLE_CLICK_WINDOW_S
                    )
                    action_key = "double_click" if is_double else "left_click"

                    if (
                        stabilizer.discrete_ready()
                        and not pose["fired"]
                        and now - last_action_time[action_key] > ACTION_COOLDOWN_S[action_key]
                    ):

                        move_cursor(*aim_point())

                        if is_double:
                            ok = controller.double_click()
                            pending_click_time = None
                        else:
                            ok = controller.left_click()
                            pending_click_time = now

                        record_action("gesture", ok)
                        last_action_time[action_key] = now
                        pose["fired"] = True

                # -----------------------------
                # RIGHT CLICK
                # -----------------------------

                elif gesture_label == "right_click":

                    if (
                        stabilizer.discrete_ready()
                        and not pose["fired"]
                        and now - last_action_time["right_click"] > ACTION_COOLDOWN_S["right_click"]
                    ):

                        move_cursor(*aim_point())

                        ok = controller.right_click()
                        record_action("gesture", ok)

                        last_action_time["right_click"] = now
                        pose["fired"] = True

                # -----------------------------
                # SCROLL
                # -----------------------------

                elif gesture_label == "scroll":

                    if (
                        stabilizer.discrete_ready()
                        and now - last_scroll_time > 0.08
                    ):

                        offset = lm[8].y - 0.5

                        if abs(offset) > SCROLL_DEADZONE:

                            scroll_speed = int(
                                np.interp(
                                    abs(offset) - SCROLL_DEADZONE,
                                    [0, 0.5 - SCROLL_DEADZONE],
                                    [1, 10]
                                )
                            )

                            direction = -1 if offset > 0 else 1

                            controller.scroll(direction * max(1, scroll_speed))

                            last_scroll_time = now

            else:

                # -----------------------------
                # HAND LOST - error recovery
                # -----------------------------

                hand_lost_streak += 1

                if hand_lost_streak >= HAND_LOST_GRACE_FRAMES:

                    stabilizer.reset()
                    pending_click_time = None
                    pose = {"label": None, "fired": False}
                    anchor_xy = None
                    hand_present = False
                    drag_release_streak = 0

                    # Release a gesture-held drag (a voice-held drag stays
                    # until "drop" or Stop).
                    if drag_state.owner == "gesture":
                        ok = drag_state.end("gesture")
                        record_action("gesture", ok)

            # -----------------------------
            # FPS (exponential average so the dashboard number is readable)
            # -----------------------------

            curr_time = time.time()

            inst_fps = 1 / (
                curr_time
                - prev_time
                + 1e-9
            )

            fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

            prev_time = curr_time

            latency_ms = (curr_time - frame_start_time) * 1000.0

            # -----------------------------
            # UPDATE TELEMETRY
            # -----------------------------

            telemetry["gesture"] = gesture_label
            telemetry["fps"] = round(fps_ema, 1)
            telemetry["confidence"] = round(confidence, 2)
            telemetry["latency_ms"] = round(latency_ms, 1)
            telemetry["dragging"] = drag_state.active()
            telemetry["hand_detected"] = hand_found

            send_telemetry()

            # -----------------------------
            # HUD
            # -----------------------------

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (0, 0),
                (w, 55),
                (0, 0, 0),
                -1
            )

            cv2.addWeighted(
                overlay,
                0.5,
                frame,
                0.5,
                0,
                frame
            )

            drag_tag = " | DRAGGING" if drag_state.active() else ""

            cv2.putText(
                frame,
                (
                    f"Gesture: "
                    f"{gesture_label.upper()} | "
                    f"FPS: {fps_ema:.0f} | "
                    f"Conf: {confidence:.0%} | "
                    f"Latency: {latency_ms:.0f}ms"
                    f"{drag_tag}"
                ),
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 150),
                2
            )

            cv2.putText(
                frame,
                "Q to quit | C to calibrate | "
                "Kalman smoothed | adaptive ROI",
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (150, 150, 150),
                1
            )

            # Encoding + disk write happen on the publisher thread, so the
            # tracking loop never waits for them.
            if curr_time - last_frame_publish_time > (1.0 / 12.0):
                publisher.submit(frame)
                last_frame_publish_time = curr_time

            if HEADLESS:
                key = 0xFF
            else:
                cv2.imshow(
                    "AI Virtual Mouse — M.Tech Project",
                    frame
                )
                key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c") and not calibrating:
                calibrating = True
                calib_samples = []
                calib_start_time = time.time()
                print("[CALIBRATION] Started.", flush=True)

    except KeyboardInterrupt:

        print(
            "[SYSTEM] Interrupted.",
            flush=True
        )

    except Exception as e:

        telemetry["camera_status"] = "error"
        telemetry["camera_error"] = f"Runtime error: {e}"
        print(
            f"[ERROR] Runtime error: {type(e).__name__}: {e}",
            flush=True
        )
        exit_code = 1

    finally:

        _shutdown(cap)

    return exit_code


# -------------------------------------------------
# START
# -------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
