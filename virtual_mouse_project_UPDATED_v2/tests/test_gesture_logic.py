"""
Gesture-loop tests: drive the REAL virtual_mouse.main() with a fake camera,
scripted hand landmarks, a simulated clock and a recorder in place of
pyautogui. No webcam, display server input or microphone is used.

Run (needs an X display only because pyautogui asks for the screen size;
on Windows nothing extra is needed):
    xvfb-run -a python -m unittest tests.test_gesture_logic -v     # Linux
    python -m unittest tests.test_gesture_logic -v                  # Windows
"""
import os
import sys
import types
import unittest

os.environ["HEADLESS"] = "1"
os.environ["VM_DASHBOARD_LAUNCH_TOKEN"] = "t" * 40          # skip the console login prompt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:                                    # pyautogui's optional MouseInfo helper exits when
    import tkinter                      # tkinter is missing (Linux CI only; Windows Python has it)
except ImportError:
    sys.modules.setdefault("mouseinfo", types.ModuleType("mouseinfo"))

import mediapipe as _mp
if not hasattr(_mp, "solutions"):       # newer mediapipe wheels dropped the legacy API the project pins
    _fake = types.ModuleType("mediapipe")  # (0.10.14); these tests replace the hand model anyway
    _fake.solutions = types.SimpleNamespace(
        hands=types.SimpleNamespace(
            Hands=lambda **k: types.SimpleNamespace(close=lambda: None),
            HAND_CONNECTIONS=[]),
        drawing_utils=types.SimpleNamespace(draw_landmarks=lambda *a, **k: None))
    sys.modules["mediapipe"] = _fake

import numpy as np
import pyautogui
import virtual_mouse as vm

FPS = 30.0


def hand(pose, dx=0.0, dy=0.0):
    """21 synthetic MediaPipe landmarks for an upright right hand (normalised)."""
    L = [types.SimpleNamespace(x=0.5, y=0.9, z=0.0) for _ in range(21)]

    def put(i, x, y):
        L[i].x, L[i].y = x + dx, y + dy

    put(0, 0.50, 0.90)                                  # wrist
    mcp_x = {5: 0.42, 9: 0.50, 13: 0.58, 17: 0.66}
    up = {                                              # which fingers are extended
        "move": (1,), "scroll": (1, 2), "left_click": (1, 2, 3, 4), "idle": (),
        "right_click": (1,), "drag": (1,),
    }[pose]
    for n, base in enumerate((5, 9, 13, 17), start=1):
        x = mcp_x[base]
        put(base, x, 0.62)
        put(base + 1, x, 0.50)                          # PIP
        put(base + 2, x, 0.43 if n in up else 0.56)     # DIP
        put(base + 3, x, 0.35 if n in up else 0.58)     # TIP
    put(1, 0.44, 0.82); put(2, 0.40, 0.75); put(3, 0.37, 0.70)
    put(4, 0.34, 0.66)                                  # thumb tip (far from fingers)
    if pose == "right_click":                           # thumb tip touches index tip
        put(4, 0.425, 0.37)
    if pose == "drag":                                  # thumb tip touches middle tip, index up
        put(4, 0.505, 0.37 + 0.0)
        put(12, 0.50, 0.40); put(11, 0.50, 0.50)        # middle partly curled to meet the thumb
    return L


class SimTime:
    def __init__(self):
        self.t = 5000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def __getattr__(self, name):
        import time as _t
        return getattr(_t, name)


class Harness:
    """Runs main() over a scripted list of per-frame poses (None = no hand)."""

    def __init__(self, frames):
        self.frames = frames
        self.idx = -1
        self.calls = []
        self.sim = SimTime()
        self.exit_code = None

    def run(self):
        h = self

        class FakeGrabber:
            def __init__(self, *a, **k):
                pass

            def start(self, *a, **k):
                return self

            def isOpened(self):
                return True

            def read(self):
                h.idx += 1
                h.sim.t += 1.0 / FPS
                if h.idx >= len(h.frames):
                    vm.STOP_EVENT.set()
                return True, np.zeros((480, 640, 3), np.uint8)

            def release(self):
                h.calls.append(("camera_released",))

        class FakeHands:
            def process(self, rgb):
                item = h.frames[min(h.idx, len(h.frames) - 1)]
                if item is None:
                    return types.SimpleNamespace(multi_hand_landmarks=None)
                pose, dx, dy = (item + (0, 0))[:3] if isinstance(item, tuple) else (item, 0, 0)
                lm = hand(pose, dx, dy)
                return types.SimpleNamespace(multi_hand_landmarks=[types.SimpleNamespace(landmark=lm)])

            def close(self):
                pass

        rec = h.calls
        saved = {}

        def patch(obj, name, value):
            saved[(id(obj), name)] = (obj, name, getattr(obj, name))
            setattr(obj, name, value)

        for fn in ("moveTo", "click", "doubleClick", "scroll", "mouseDown", "mouseUp", "hotkey", "press"):
            patch(pyautogui, fn, (lambda n: (lambda *a, **k: rec.append((n, a, k, h.idx))))(fn))

        patch(vm, "FrameGrabber", FakeGrabber)
        patch(vm, "hands_model", FakeHands())
        patch(vm, "mp_draw", types.SimpleNamespace(draw_landmarks=lambda *a, **k: None))
        patch(vm, "time", h.sim)
        patch(vm, "start_voice_engine", lambda: None)
        patch(vm, "send_telemetry", lambda force=False: None)
        patch(vm, "send_config", lambda: None)
        patch(vm.cv2, "waitKey", lambda ms: 0xFF)
        patch(vm, "publisher", types.SimpleNamespace(submit=lambda f: None, close=lambda: None))

        vm.STOP_EVENT.clear()
        vm.drag_state.owner = None
        for k in ("gesture_actions", "voice_actions", "actions_ok", "actions_failed"):
            vm.telemetry[k] = 0
        try:
            self.exit_code = vm.main()
        finally:
            for obj, name, old in saved.values():
                setattr(obj, name, old)
        return self

    def names(self, *wanted):
        return [c for c in self.calls if c[0] in wanted]


def seq(*parts):
    out = []
    for pose, n, *rest in parts:
        out += [(pose, *(rest if rest else (0, 0)))] * n if pose is not None else [None] * n
    return out


class ClassificationTests(unittest.TestCase):
    def cls(self, pose, prev=None, **kw):
        return vm.classify_gesture(hand(pose), 640, 480, prev=prev, **kw)[0]

    def test_six_gestures(self):
        self.assertEqual(self.cls("move"), "move")
        self.assertEqual(self.cls("left_click"), "left_click")
        self.assertEqual(self.cls("right_click"), "right_click")
        self.assertEqual(self.cls("scroll"), "scroll")
        self.assertEqual(self.cls("drag"), "drag")
        self.assertEqual(self.cls("idle"), "idle")

    def test_pinch_hysteresis(self):
        lm = hand("right_click")
        scale = vm.hand_scale(lm, 640, 480)
        # place the thumb tip exactly 0.40 palm-sizes below the index tip:
        # above the 0.35 pinch threshold, below the 0.35*1.35 release threshold
        lm[4].x, lm[4].y = lm[8].x, lm[8].y + 0.40 * scale / 480.0
        d = np.hypot((lm[4].x - lm[8].x) * 640, (lm[4].y - lm[8].y) * 480) / scale
        self.assertAlmostEqual(d, 0.40, places=2)
        self.assertNotEqual(vm.classify_gesture(lm, 640, 480, prev=None)[0], "right_click")
        self.assertEqual(vm.classify_gesture(lm, 640, 480, prev="right_click")[0], "right_click")


class StabilizerTests(unittest.TestCase):
    def test_holds_previous_gesture_instead_of_raw_flicker(self):
        s = vm.GestureStabilizer(window=6, min_confidence=0.55, discrete_hold_frames=3)
        for _ in range(6):
            s.update("drag", 0.9)
        self.assertEqual(s.current, "drag")
        # alternating noise: no majority -> keep "drag", do not follow the raw label
        out = [s.update(g, 0.9) for g in ("move", "drag", "move", "drag")]
        self.assertEqual(set(out), {"drag"})

    def test_switches_after_majority(self):
        s = vm.GestureStabilizer()
        for _ in range(6):
            s.update("move", 0.9)
        res = [s.update("left_click", 0.9) for _ in range(6)]
        self.assertEqual(res[-1], "left_click")
        self.assertEqual(res[0], "move")       # does not switch on the first frame

    def test_low_confidence_frames_do_not_vote_and_go_stale(self):
        s = vm.GestureStabilizer()
        for _ in range(6):
            s.update("move", 0.9)
        for _ in range(vm.GestureStabilizer.MAX_STALE):
            s.update("unknown", 0.5)
        self.assertIsNone(s.current)           # an unclassifiable pose cannot hold a gesture forever

    def test_discrete_ready_needs_hold(self):
        s = vm.GestureStabilizer(discrete_hold_frames=3)
        s.update("left_click", 0.95)
        self.assertFalse(s.discrete_ready())
        s.update("left_click", 0.95); s.update("left_click", 0.95)
        self.assertTrue(s.discrete_ready())


class LoopTests(unittest.TestCase):
    def test_pyautogui_pause_removed(self):
        self.assertEqual(pyautogui.PAUSE, 0)

    def test_held_open_palm_clicks_exactly_once_at_the_aimed_spot(self):
        frames = seq(("move", 20), ("left_click", 90, 0.06, 0.0), ("move", 10, 0.06, 0.0))
        h = Harness(frames).run()
        self.assertEqual(h.exit_code, 0)
        clicks = h.names("click", "doubleClick")
        self.assertEqual(len(clicks), 1, clicks)          # was: one click every 0.35 s
        self.assertEqual(clicks[0][0], "click")

        moves = h.names("moveTo")
        aimed_x = [c for c in moves if c[3] < 20][-1][1][0]          # last pointer-phase position
        before_click = [c for c in moves if c[3] <= clicks[0][3]][-1][1][0]
        self.assertLessEqual(abs(before_click - aimed_x), vm.CURSOR_DEADZONE_PX)
        # while the open palm drifted 6% of the frame to the right (~77 px of screen),
        # the cursor never followed it
        palm_moves = [c for c in moves if 20 <= c[3] < 110]
        self.assertTrue(all(abs(c[1][0] - aimed_x) <= vm.CURSOR_DEADZONE_PX for c in palm_moves), palm_moves)

    def test_held_pinch_right_clicks_exactly_once(self):
        h = Harness(seq(("move", 20), ("right_click", 90), ("move", 10))).run()
        rc = [c for c in h.calls if c[0] == "click" and c[2].get("button") == "right"]
        self.assertEqual(len(rc), 1, h.names("click"))

    def test_second_palm_within_window_is_a_double_click(self):
        h = Harness(seq(("move", 20), ("left_click", 12), ("move", 6), ("left_click", 12), ("move", 15))).run()
        names = [c[0] for c in h.names("click", "doubleClick")]
        self.assertEqual(names, ["click", "doubleClick"], names)

    def test_palm_again_after_window_is_a_single_click(self):
        h = Harness(seq(("move", 20), ("left_click", 12), ("move", 40), ("left_click", 12), ("move", 15))).run()
        names = [c[0] for c in h.names("click", "doubleClick")]
        self.assertEqual(names, ["click", "click"], names)

    def test_drag_survives_one_flickered_frame_and_releases_after_unpinch(self):
        frames = seq(("move", 15), ("drag", 20)) + ["move"] + seq(("drag", 20), ("move", 15))
        h = Harness(frames).run()
        downs, ups = h.names("mouseDown"), h.names("mouseUp")
        self.assertEqual(len(downs), 1, downs)
        self.assertEqual(len(ups), 1, ups)
        self.assertLess(h.calls.index(downs[0]), h.calls.index(ups[0]))
        self.assertFalse(vm.drag_state.active())

    def test_hand_loss_releases_a_gesture_drag(self):
        h = Harness(seq(("move", 15), ("drag", 20), (None, 14))).run()
        self.assertEqual(len(h.names("mouseDown")), 1)
        self.assertEqual(len(h.names("mouseUp")), 1)

    def test_stop_while_dragging_releases_the_button(self):
        h = Harness(seq(("move", 15), ("drag", 20))).run()       # STOP arrives mid-drag
        self.assertEqual(len(h.names("mouseUp")), 1)
        self.assertIn(("camera_released",), h.calls)

    def test_scroll_needs_hold_and_ignores_the_centre_band(self):
        h = Harness(seq(("move", 10), ("scroll", 2), ("move", 10))).run()
        self.assertEqual(h.names("scroll"), [])                  # 2-frame pass-through: no scroll burst
        frames = [("scroll", 0, 0.0)] * 30                       # tip y = 0.35 -> above centre -> scroll up
        h = Harness(frames).run()
        scrolls = h.names("scroll")
        self.assertTrue(len(scrolls) > 3)
        self.assertTrue(all(c[1][0] > 0 for c in scrolls))

    def test_counters_and_dragging_flag(self):
        Harness(seq(("move", 15), ("left_click", 12), ("move", 10))).run()
        self.assertEqual(vm.telemetry["gesture_actions"], 1)
        self.assertEqual(vm.telemetry["actions_ok"], 1)
        self.assertEqual(vm.telemetry["actions_failed"], 0)
        self.assertEqual(vm.telemetry["camera_status"], "stopped")

    def test_voice_and_gesture_share_one_drag_owner(self):
        vm.drag_state.owner = None
        vm.pyautogui.mouseDown = lambda *a, **k: None
        vm.pyautogui.mouseUp = lambda *a, **k: None
        self.assertTrue(vm._voice_drag_start())
        self.assertEqual(vm.drag_state.owner, "voice")
        self.assertTrue(vm.telemetry["dragging"])
        self.assertFalse(vm.drag_state.end("gesture"))          # a gesture cannot drop a voice drag
        self.assertTrue(vm._voice_drag_end())                    # but the voice "drop" can
        self.assertFalse(vm.drag_state.active())
        self.assertFalse(vm.telemetry["dragging"])


if __name__ == "__main__":
    unittest.main()
