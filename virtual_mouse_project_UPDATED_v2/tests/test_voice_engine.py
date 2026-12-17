"""
Unit tests for voice_engine.py using a fake microphone, a fake Vosk
recognizer and a simulated clock (so timing is deterministic and no audio
hardware, Vosk model, cv2 or pyautogui is needed).

Run from the project folder:   python -m unittest tests.test_voice_engine -v
"""
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import voice_engine as ve

with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "commands.json"),
          encoding="utf-8") as f:
    COMMANDS = json.load(f)

BLOCK_S = 0.1
SPEECH = (np.ones(1600, dtype=np.int16) * 3000).tobytes()
SILENCE = (np.ones(1600, dtype=np.int16) * 20).tobytes()


class World:
    """Scripted session. script[i] = (loud, partial, final_text, conf)."""

    def __init__(self, script):
        self.script = script
        self.i = -1
        self.t = 1000.0
        self.closed = False
        self.rec_partial = ""


class FakeStream:
    rate = 16000
    name = "Fake Mic"

    def __init__(self, world, stop):
        self.w = world
        self.stop = stop

    def read(self):
        self.w.i += 1
        self.w.t += BLOCK_S
        if self.w.i >= len(self.w.script):
            self.stop.set()
            return SILENCE
        return SPEECH if self.w.script[self.w.i][0] else SILENCE

    def close(self):
        self.w.closed = True


class FakeRec:
    """Behaves like Vosk: keeps a running hypothesis (partial), and after a
    final result the decoder is reset, so the same words are not reported again."""

    def __init__(self, world):
        self.w = world
        self.hyp = ""
        self.consumed = None
        self._final_text = ""
        self._conf = 1.0

    def SetWords(self, v):
        pass

    def SetPartialWords(self, v):
        pass

    def _row(self):
        i = min(max(self.w.i, 0), len(self.w.script) - 1)
        row = self.w.script[i]
        return row + (1.0,) if len(row) < 4 else row

    def AcceptWaveform(self, data):
        loud, partial, final, conf = self._row()
        self._conf = conf
        if final is not None and partial is None:
            self._final_text = final
            return True
        if partial is None:
            return False
        if partial == "":
            self.hyp, self.consumed = "", None
        elif self.consumed is not None and partial == self.consumed:
            pass                      # decoder was reset; unchanged audio-tail adds nothing
        else:
            self.consumed = None
            self.hyp = partial
        return False

    def PartialResult(self):
        return json.dumps({"partial": self.hyp})

    def Result(self):
        text = self._final_text
        self.hyp, self.consumed = "", text
        return self._mk(text, self._conf)

    def FinalResult(self):
        text = self.hyp
        self.hyp, self.consumed = "", text
        return self._mk(text, self._conf)

    @staticmethod
    def _mk(text, conf):
        words = [{"word": w, "conf": conf} for w in (text or "").split()]
        return json.dumps({"text": text or "", "result": words})


def run_session(script, *, grammar=True, min_conf=0.5, cooldown=1.2, ok=True):
    tel = {}
    stop = threading.Event()
    world = World(script)
    executed = []
    logs = []

    def execute(key):
        executed.append((key, world.t))
        return ok

    def rec_factory(model, rate, grammar_json):
        world.grammar_json = grammar_json
        return FakeRec(world)

    eng = ve.VoiceEngine(
        model_path="x", commands=COMMANDS, execute=execute, telemetry=tel,
        log=logs.append, stop_event=stop, use_grammar=grammar, min_conf=min_conf,
        cooldown_s=cooldown, clock=lambda: world.t,
        stream_factory=lambda: FakeStream(world, stop),
        model_loader=lambda p: object(), recognizer_factory=rec_factory)
    eng._run_once()
    return eng, tel, executed, logs, world


QUIET = [(False, None, None, 1.0)] * 8      # calibration blocks


def say(words_progress, tail_silence=12, conf=1.0):
    """words_progress: list of partial strings, one per loud block."""
    blocks = [(True, p, None, conf) for p in words_progress]
    blocks += [(False, "" if False else words_progress[-1], None, conf)] * tail_silence
    return blocks


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.m = ve.PhraseMatcher(COMMANDS)

    def test_all_37_commands_loaded(self):
        self.assertEqual(len(set(self.m.phrase_to_key.values())), 37)
        self.assertEqual(len(self.m.phrase_to_key), 71)

    def test_exact_match_every_phrase(self):
        for key, phrases in COMMANDS.items():
            for p in phrases:
                self.assertEqual(self.m.match(p).key, key, p)

    def test_old_substring_false_positives_are_gone(self):
        for text in ("what is the clock", "center", "commute", "the block", "recut", "reentry"):
            self.assertIsNone(self.m.match(text, strict=True), text)
            self.assertIsNone(self.m.match(text, strict=False), text)

    def test_loose_mode_whole_words_short_utterance(self):
        self.assertEqual(self.m.match("please open chrome", strict=False).key, "OPEN_CHROME")
        self.assertEqual(self.m.match("Open  Chrome!", strict=False).key, "OPEN_CHROME")
        self.assertIsNone(self.m.match("please open chrome for me right now", strict=False))
        self.assertIsNone(self.m.match("please open chrome", strict=True))

    def test_longest_phrase_wins(self):
        self.assertEqual(self.m.match("copy that").key, "COPY")
        self.assertEqual(self.m.match("lock screen").key, "LOCK")

    def test_prefix_detection(self):
        self.assertTrue(self.m.is_proper_prefix("copy"))      # copy -> copy that
        self.assertTrue(self.m.is_proper_prefix("open"))
        self.assertFalse(self.m.is_proper_prefix("left click"))

    def test_grammar_phrases_reports_unknown_words(self):
        kept, dropped = self.m.grammar_phrases(lambda w: w != "minimise")
        self.assertIn("minimise", dropped)
        self.assertNotIn("minimise", kept)
        self.assertIn("minimize", kept)


class EngineTests(unittest.TestCase):
    def test_command_fires_once_after_speech_ends(self):
        script = QUIET + say(["left", "left", "left click", "left click"])
        eng, tel, ex, logs, w = run_session(script)
        self.assertEqual([k for k, _ in ex], ["LEFT_CLICK"])
        self.assertFalse(any("suppressed" in l for l in logs), logs)   # finalised exactly once
        self.assertEqual(tel["voice_command"], "LEFT_CLICK")
        self.assertTrue(tel["voice_ok"])
        self.assertEqual(tel["voice_mode"], "grammar")
        # speech-end -> execution latency is about the 0.4 s end-of-utterance wait
        self.assertTrue(0.3 <= tel["voice_latency_ms"] / 1000 <= 0.7, tel["voice_latency_ms"])

    def test_partial_results_never_execute_by_themselves(self):
        # keeps changing, never ends before the script finishes? it ends via silence tail,
        # but the command must only fire ONCE and only with the final text
        script = QUIET + say(["right", "right click", "right click", "right click"])
        _, _, ex, _, _ = run_session(script)
        self.assertEqual([k for k, _ in ex], ["RIGHT_CLICK"])

    def test_prefix_command_waits_for_longer_phrase(self):
        # "copy" is also the start of "copy that": engine waits longer than 0.4 s
        script = QUIET + [(True, "copy", None, 1.0)] * 2 + [(False, "copy", None, 1.0)] * 6 \
            + [(True, "copy that", None, 1.0)] * 2 + [(False, "copy that", None, 1.0)] * 12
        _, tel, ex, _, _ = run_session(script)
        self.assertEqual(len(ex), 1)
        self.assertEqual(ex[0][0], "COPY")
        self.assertEqual(tel["voice"], "copy that")        # decoded the full phrase, not "copy"

    def test_plain_copy_still_works_after_prefix_wait(self):
        script = QUIET + [(True, "copy", None, 1.0)] * 2 + [(False, "copy", None, 1.0)] * 14
        _, tel, ex, _, _ = run_session(script)
        self.assertEqual([k for k, _ in ex], ["COPY"])
        self.assertTrue(tel["voice_latency_ms"] >= 800)    # waited 0.85 s on purpose

    def test_low_confidence_rejected(self):
        script = QUIET + say(["lock", "lock"], conf=0.2)
        _, tel, ex, logs, _ = run_session(script, min_conf=0.5)
        self.assertEqual(ex, [])
        self.assertTrue(any("Rejected" in l for l in logs))

    def test_unknown_marker_ignored(self):
        script = QUIET + say(["unk", "open unk"])
        _, _, ex, logs, _ = run_session(script)
        self.assertEqual(ex, [])

    def test_free_form_mode_uses_strict_whole_word_matching(self):
        script = QUIET + say(["what is the clock"])
        _, tel, ex, _, _ = run_session(script, grammar=False)
        self.assertEqual(ex, [])                            # old code would have LOCKED the PC
        self.assertEqual(tel["voice_mode"], "free-form")

    def test_cooldown_suppresses_immediate_repeat(self):
        gap = [(False, "", None, 1.0)] * 1
        script = QUIET + say(["scroll down", "scroll down"], tail_silence=5) + gap \
            + say(["scroll down", "scroll down"], tail_silence=12)
        _, _, ex, logs, _ = run_session(script, cooldown=1.2)
        self.assertEqual(len(ex), 1, ex)
        self.assertTrue(any("suppressed" in l for l in logs))

    def test_same_command_allowed_again_after_cooldown(self):
        gap = [(False, "", None, 1.0)] * 10
        script = QUIET + say(["scroll down", "scroll down"], tail_silence=6) + gap \
            + say(["scroll down", "scroll down"], tail_silence=12)
        _, _, ex, logs, _ = run_session(script, cooldown=1.2)
        self.assertEqual(len(ex), 2, (ex, logs))

    def test_failed_action_is_reported(self):
        script = QUIET + say(["left click"])
        _, tel, ex, logs, _ = run_session(script, ok=False)
        self.assertFalse(tel["voice_ok"])
        self.assertTrue(any("FAILED" in l for l in logs))

    def test_vosk_final_result_path(self):
        script = QUIET + [(True, "volume up", None, 1.0), (True, None, "volume up", 1.0)] + [(False, None, None, 1.0)] * 3
        _, _, ex, _, _ = run_session(script)
        self.assertEqual([k for k, _ in ex], ["VOLUME_UP"])

    def test_stream_closed_and_levels_published(self):
        script = QUIET + say(["mute"])
        eng, tel, ex, _, w = run_session(script)
        self.assertTrue(w.closed)
        levels = eng.drain_levels()
        self.assertTrue(len(levels) > 10 and max(levels) > 0.3 and min(levels) < 0.1)
        self.assertEqual(eng.drain_levels(), [])


class InitFailureTests(unittest.TestCase):
    def test_missing_model_is_reported_as_vosk_error(self):
        tel, stop = {}, threading.Event()
        eng = ve.VoiceEngine(model_path="/nonexistent/model", commands=COMMANDS,
                             execute=lambda k: True, telemetry=tel, log=lambda m: None,
                             stop_event=stop)
        with self.assertRaises(ve.VoiceInitError) as cm:
            eng._run_once()
        self.assertTrue(cm.exception.fatal)
        self.assertEqual(cm.exception.component, "vosk")

    def test_supervisor_reports_missing_model_without_crashing(self):
        tel, stop = {}, threading.Event()
        logs = []
        eng = ve.VoiceEngine(model_path="/nonexistent/model", commands=COMMANDS,
                             execute=lambda k: True, telemetry=tel, log=logs.append,
                             stop_event=stop)
        eng.start()
        for _ in range(50):
            if tel.get("voice_error"):
                break
            threading.Event().wait(0.05)
        eng.stop(timeout=2)
        self.assertIn(tel["vosk_status"], ("error", "unavailable"))
        self.assertIn("model", tel["voice_error"].lower())
        self.assertEqual(sum("ERROR" in l for l in logs), 1)    # logged once, not every retry

    def test_missing_microphone_library_reported_as_mic_error(self):
        tel, stop = {}, threading.Event()
        eng = ve.VoiceEngine(model_path="x", commands=COMMANDS, execute=lambda k: True,
                             telemetry=tel, log=lambda m: None, stop_event=stop,
                             model_loader=lambda p: object(),
                             recognizer_factory=lambda m, r, g: None)
        try:
            import pyaudio  # noqa
            self.skipTest("PyAudio is installed here")
        except ImportError:
            pass
        with self.assertRaises(ve.VoiceInitError) as cm:
            eng._run_once()
        self.assertEqual(cm.exception.component, "mic")

    def test_stream_failure_mid_session_propagates_and_closes(self):
        tel, stop = {}, threading.Event()
        closed = []

        class Dying:
            rate = 16000
            name = "x"

            def read(self):
                raise OSError("device unplugged")

            def close(self):
                closed.append(1)

        eng = ve.VoiceEngine(model_path="x", commands=COMMANDS, execute=lambda k: True,
                             telemetry=tel, log=lambda m: None, stop_event=stop,
                             stream_factory=lambda: Dying(), model_loader=lambda p: object(),
                             recognizer_factory=lambda m, r, g: FakeRec(World([(False, None, None, 1.0)])))
        with self.assertRaises(OSError):
            eng._run_once()
        self.assertEqual(closed, [1])


if __name__ == "__main__":
    unittest.main()
