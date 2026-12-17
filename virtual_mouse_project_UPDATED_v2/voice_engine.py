"""
voice_engine.py

Offline voice-command engine (Vosk) used by virtual_mouse.py.

Why this module exists
----------------------
The original pipeline (speech_recognition listen() -> WAV -> a brand-new
KaldiRecognizer per utterance -> substring match) had four problems that
this module fixes without removing a single supported command:

1. Accuracy of command matching
   - Matching was `phrase in utterance` (substring). "what is the clock"
     triggered LOCK, "center" triggered ENTER, "commute" triggered MUTE.
     Matching is now whole-phrase / whole-word (see PhraseMatcher).
   - Vosk is given a *grammar* made of the project's own phrases (plus
     "[unk]"), so it decides between ~70 known phrases instead of
     transcribing arbitrary English. If the model or Vosk build does not
     support a grammar, or a phrase contains a word missing from the
     model vocabulary, that is detected and logged, and the engine falls
     back to free-form decoding with strict whole-word matching.
   - Commands run on FINAL results only. Partial results are used only for
     live feedback and to decide when an utterance has ended, so a phrase
     can never fire from several partial hypotheses.
   - Per-word confidence (SetWords(True)) is checked against
     VM_VOICE_MIN_CONF before anything is executed.

2. Latency
   - ONE persistent microphone stream and ONE recognizer for the whole
     session (no per-utterance stream/recognizer construction, no ambient
     calibration pause, no 4 s phrase window).
   - 100 ms audio blocks are fed straight into Vosk.
   - Utterance end is detected after ~0.4 s of no new words (0.85 s only
     when the words so far are the start of a longer command, e.g. "copy"
     vs "copy that"), instead of waiting for the library's endpointer.
   - Latency is measured from the last moment speech activity was seen to
     the moment the action returned, and published as voice_latency_ms.

3. Reliability
   - Missing microphone, PyAudio missing, device busy, model missing and
     Vosk missing are each reported separately (vosk_status, mic_status,
     voice_error) instead of silently doing nothing.
   - Stream errors end the session cleanly (stream closed) and the
     supervisor retries with a back-off; permanent problems retry slowly
     and are logged once, not every 2 s.
   - stop() closes the stream and joins the thread.

4. Observability
   - Publishes mic level (for the dashboard waveform), partial text,
     last command, success/failure, sequence counter, mode and device.

No third-party dependency is added: PyAudio, Vosk and numpy are already in
requirements.txt. This module does not import cv2 or pyautogui, so it can
be tested on any machine (python voice_engine.py --help).
"""

import argparse
import collections
import json
import os
import re
import sys
import threading
import time

import numpy as np

# ---------------------------------------------------------------------
# Text normalisation and command matching
# ---------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9']+")

# Extra words tolerated around a phrase when decoding is free-form
# (grammar mode only ever returns an exact phrase, so this is not used there).
LOOSE_EXTRA_WORDS = 2


def normalize_text(text):
    """Lower-case, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    return " ".join(_WORD_RE.findall(str(text).lower()))


def _contains_words(words, pwords):
    n = len(pwords)
    if n == 0 or n > len(words):
        return False
    for i in range(len(words) - n + 1):
        if words[i:i + n] == pwords:
            return True
    return False


class Match:
    __slots__ = ("key", "phrase", "kind")

    def __init__(self, key, phrase, kind):
        self.key = key
        self.phrase = phrase
        self.kind = kind

    def __repr__(self):
        return f"Match({self.key!r}, {self.phrase!r}, {self.kind})"


class PhraseMatcher:
    """Maps recognised text to a command key.

    strict=True  : the whole utterance must equal one command phrase.
    strict=False : a phrase must appear as whole words inside a SHORT
                   utterance (at most LOOSE_EXTRA_WORDS extra words), longest
                   phrase first. A bare substring never matches.
    """

    def __init__(self, commands, allowed_keys=None):
        self.entries = []          # (normalised phrase, tuple(words), key)
        self.phrase_to_key = {}
        for key, phrases in commands.items():
            if allowed_keys is not None and key not in allowed_keys:
                continue
            for p in phrases:
                n = normalize_text(p)
                if not n:
                    continue
                if n in self.phrase_to_key:
                    continue       # first definition wins; duplicates are ignored
                self.phrase_to_key[n] = key
                self.entries.append((n, tuple(n.split()), key))
        self.entries.sort(key=lambda e: len(e[1]), reverse=True)
        self.max_words = max((len(e[1]) for e in self.entries), default=0)
        self._phrases = set(self.phrase_to_key)

    def is_exact(self, norm):
        return norm in self._phrases

    def is_proper_prefix(self, norm):
        """True if `norm` is the beginning of a LONGER command phrase."""
        if not norm:
            return False
        pre = norm + " "
        return any(p.startswith(pre) for p in self._phrases)

    def match(self, text, strict=True):
        norm = normalize_text(text)
        if not norm:
            return None
        key = self.phrase_to_key.get(norm)
        if key is not None:
            return Match(key, norm, "exact")
        if strict:
            return None
        words = norm.split()
        for phrase, pwords, key in self.entries:
            if len(words) > len(pwords) + LOOSE_EXTRA_WORDS:
                continue
            if _contains_words(words, list(pwords)):
                return Match(key, phrase, "loose")
        return None

    def grammar_phrases(self, has_word=None):
        """Phrases for a Vosk grammar. Phrases containing a word that the
        model vocabulary lacks are returned separately (they cannot be
        recognised in grammar mode)."""
        kept, dropped = [], []
        for p in sorted(self._phrases):
            if has_word is not None and not all(has_word(w) for w in p.split()):
                dropped.append(p)
            else:
                kept.append(p)
        return kept, dropped


# ---------------------------------------------------------------------
# Audio input
# ---------------------------------------------------------------------

class VoiceInitError(Exception):
    """Initialisation problem. fatal=True means retrying quickly is
    pointless (model missing, package missing)."""

    def __init__(self, message, component="mic", fatal=False, status=None):
        super().__init__(message)
        self.component = component
        self.fatal = fatal
        self.status = status


def block_rms(data):
    if not data:
        return 0.0
    x = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


class PyAudioStream:
    """One persistent 16-bit mono input stream."""

    def __init__(self, device_index=None, block_ms=100, preferred_rate=16000):
        try:
            import pyaudio
        except ImportError as e:
            raise VoiceInitError(
                "PyAudio is not installed, so the microphone cannot be opened "
                "(pip install PyAudio).", component="mic", fatal=True,
                status="unavailable") from e

        self._pa = pyaudio.PyAudio()
        self._stream = None
        try:
            if device_index is None:
                try:
                    info = self._pa.get_default_input_device_info()
                except (IOError, OSError) as e:
                    raise VoiceInitError(
                        "No microphone found. Connect a microphone and check "
                        "Windows Settings > Privacy > Microphone.",
                        component="mic", status="unavailable") from e
            else:
                try:
                    info = self._pa.get_device_info_by_index(int(device_index))
                except Exception as e:
                    raise VoiceInitError(
                        f"Microphone index {device_index} does not exist "
                        "(run: python voice_engine.py --list-devices).",
                        component="mic", status="unavailable") from e

            if int(info.get("maxInputChannels", 0)) < 1:
                raise VoiceInitError(
                    f"Device '{info.get('name')}' has no input channels.",
                    component="mic", status="unavailable")

            self.name = str(info.get("name", "unknown"))
            index = int(info["index"])
            rates = [int(preferred_rate)]
            default_rate = int(info.get("defaultSampleRate", preferred_rate))
            if default_rate not in rates:
                rates.append(default_rate)

            last_err = None
            for rate in rates:
                frames = max(160, int(rate * block_ms / 1000.0))
                try:
                    self._stream = self._pa.open(
                        format=pyaudio.paInt16, channels=1, rate=rate,
                        input=True, input_device_index=index,
                        frames_per_buffer=frames)
                    self.rate = rate
                    self.frames = frames
                    break
                except (IOError, OSError) as e:
                    last_err = e
            if self._stream is None:
                raise VoiceInitError(
                    f"Could not open microphone '{self.name}': {last_err}. "
                    "It may be in use by another application or blocked by "
                    "Windows privacy settings.", component="mic",
                    status="error")
        except Exception:
            self.close()
            raise

    def read(self):
        return self._stream.read(self.frames, exception_on_overflow=False)

    def close(self):
        try:
            if self._stream is not None:
                try:
                    self._stream.stop_stream()
                except Exception:
                    pass
                self._stream.close()
        except Exception:
            pass
        finally:
            self._stream = None
            try:
                self._pa.terminate()
            except Exception:
                pass


def list_input_devices():
    import pyaudio
    pa = pyaudio.PyAudio()
    out = []
    try:
        try:
            default_idx = pa.get_default_input_device_info()["index"]
        except Exception:
            default_idx = None
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                out.append((i, info["name"], int(info["defaultSampleRate"]), i == default_idx))
    finally:
        pa.terminate()
    return out


# ---------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------

class VoiceEngine:

    def __init__(self, *, model_path, commands, execute, telemetry,
                 log=None, stop_event=None, allowed_keys=None,
                 use_grammar=True, min_conf=0.5, cooldown_s=1.2,
                 fast_finalize_s=0.40, prefix_finalize_s=0.85,
                 max_segment_s=6.0, block_ms=100, mic_index=None,
                 clock=time.time, stream_factory=None, model_loader=None,
                 recognizer_factory=None):
        self.model_path = model_path
        self.matcher = PhraseMatcher(commands, allowed_keys)
        self._execute = execute
        self.tel = telemetry
        self._log_fn = log or (lambda m: print(m, flush=True))
        self.stop_event = stop_event or threading.Event()
        self.use_grammar = use_grammar
        self.min_conf = float(min_conf)
        self.cooldown_s = float(cooldown_s)
        self.fast_finalize_s = float(fast_finalize_s)
        self.prefix_finalize_s = float(prefix_finalize_s)
        self.max_segment_s = float(max_segment_s)
        self.block_ms = int(block_ms)
        self.mic_index = mic_index
        self.clock = clock
        self._stream_factory = stream_factory
        self._model_loader = model_loader
        self._recognizer_factory = recognizer_factory

        self._model = None
        self._thread = None
        self._levels = collections.deque(maxlen=200)
        self._levels_lock = threading.Lock()
        self._last_fired = {}
        self._logged = set()
        self.seq = 0

        self._set(vosk_status="loading", mic_status="checking", voice_error="",
                  mic_level=0.0, voice_partial="", voice_seq=0,
                  voice_command="", voice_ok=None, voice_mode="",
                  mic_device="", voice_unreachable=[])

    # -- helpers ------------------------------------------------------

    def _set(self, **kw):
        self.tel.update(kw)

    def log(self, msg):
        self._log_fn(msg)

    def _log_once(self, key, msg):
        if key in self._logged:
            return
        self._logged.add(key)
        self.log(msg)

    def drain_levels(self):
        """Mic levels (0..1, one per audio block) produced since the last call."""
        with self._levels_lock:
            vals = list(self._levels)
            self._levels.clear()
        return vals

    # -- lifecycle ----------------------------------------------------

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self           # never open a second microphone stream
        self._thread = threading.Thread(target=self._supervise, name="voice-engine", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=3.0):
        self.stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout)

    # -- supervisor ---------------------------------------------------

    def _fail(self, exc_component, message, status=None):
        if exc_component == "vosk":
            self._set(vosk_status=status or "error", mic_status="idle")
        else:
            self._set(mic_status=status or "error")
        self._set(voice_error=message, asr_engine="unavailable", mic_level=0.0)
        self._log_once(("fail", message), f"[VOICE] ERROR: {message}")

    def _supervise(self):
        failures = collections.deque()
        while not self.stop_event.is_set():
            fatal = False
            try:
                self._run_once()
            except VoiceInitError as e:
                fatal = e.fatal
                self._fail(e.component, str(e), e.status)
            except Exception as e:
                self._fail("mic", f"Audio or recognition error: {type(e).__name__}: {e}")
            if self.stop_event.is_set():
                break

            now = time.time()
            failures.append(now)
            while failures and now - failures[0] > 60:
                failures.popleft()
            if fatal or len(failures) > 5:
                delay = 15.0
                self._log_once("slow-retry", "[VOICE] Retrying every 15 s until the problem is fixed.")
            else:
                delay = 2.0
            self.stop_event.wait(delay)

        self._set(mic_status="stopped", mic_level=0.0)
        if self.tel.get("vosk_status") == "ready":
            self.tel["vosk_status"] = "loaded"

    # -- initialisation -----------------------------------------------

    def _get_model(self):
        if self._model is not None:
            return self._model
        self._set(vosk_status="loading")
        t0 = time.time()
        if self._model_loader is not None:
            self._model = self._model_loader(self.model_path)
        else:
            try:
                import vosk
            except ImportError as e:
                raise VoiceInitError(
                    "The 'vosk' package is not installed (pip install vosk).",
                    component="vosk", fatal=True, status="unavailable") from e
            if not os.path.isdir(self.model_path):
                raise VoiceInitError(
                    f"Vosk model folder not found: {self.model_path}. Download "
                    "vosk-model-small-en-us-0.15 from alphacephei.com/vosk/models, "
                    "unzip it into the models folder, or set VOSK_MODEL_PATH.",
                    component="vosk", fatal=True, status="error")
            try:
                vosk.SetLogLevel(-1)
                self._model = vosk.Model(self.model_path)
            except Exception as e:
                raise VoiceInitError(
                    f"Vosk could not load the model at {self.model_path}: {e}",
                    component="vosk", fatal=True, status="error") from e
        self._set(vosk_status="loaded")
        self.log(f"[VOICE] Loaded offline Vosk model from {self.model_path} "
                 f"({time.time() - t0:.1f} s)")
        return self._model

    def _has_word(self, word):
        model = self._model
        finder = getattr(model, "vosk_model_find_word", None)
        if finder is None:
            return True
        try:
            return finder(word) >= 0
        except Exception:
            return True

    def _make_recognizer(self, rate):
        factory = self._recognizer_factory
        if factory is None:
            import vosk

            def factory(model, r, grammar):
                return vosk.KaldiRecognizer(model, r, grammar) if grammar else vosk.KaldiRecognizer(model, r)

        rec, mode = None, "free-form"
        if self.use_grammar:
            kept, dropped = self.matcher.grammar_phrases(self._has_word)
            self._set(voice_unreachable=dropped)
            if dropped:
                self.log("[VOICE] WARNING: these phrases contain words missing from the "
                         "model vocabulary and cannot be recognised in grammar mode: "
                         + ", ".join(dropped))
            if kept:
                try:
                    rec = factory(self._model, rate, json.dumps(kept + ["[unk]"]))
                    mode = "grammar"
                except Exception as e:
                    self.log(f"[VOICE] WARNING: grammar mode unavailable ({e}); using free-form decoding.")
                    rec = None
        if rec is None:
            rec = factory(self._model, rate, None)
        try:
            rec.SetWords(True)           # per-word confidence
        except Exception:
            pass
        try:
            rec.SetPartialWords(False)
        except Exception:
            pass
        return rec, mode

    def _open_stream(self):
        if self._stream_factory is not None:
            return self._stream_factory()
        return PyAudioStream(self.mic_index, block_ms=self.block_ms)

    def _run_once(self):
        self._set(mic_status="checking")
        self._get_model()
        stream = None
        try:
            stream = self._open_stream()
            rec, mode = self._make_recognizer(stream.rate)
            self._set(vosk_status="ready", mic_status="connected", voice_error="",
                      asr_engine="vosk-offline", voice_mode=mode,
                      mic_device=getattr(stream, "name", ""))
            self.log(f"[VOICE] Voice assistant active ({mode} mode, "
                     f"{getattr(stream, 'rate', '?')} Hz, mic: {getattr(stream, 'name', '?')}).")
            self._loop(stream, rec, mode)
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            self._set(mic_level=0.0)

    # -- main audio loop ---------------------------------------------

    def _loop(self, stream, rec, mode):
        strict = (mode == "grammar")
        floor = None
        calib = []
        partial_norm = ""
        last_activity = self.clock()
        seg_start = None

        while not self.stop_event.is_set():
            data = stream.read()
            now = self.clock()
            rms = block_rms(data)

            # adaptive speech threshold (display only; decoding sees all audio)
            if floor is None:
                calib.append(rms)
                if len(calib) >= 5:
                    floor = float(np.median(calib))
            else:
                thr = max(300.0, floor * 3.0)
                if rms < floor:
                    floor = 0.8 * floor + 0.2 * rms
                elif rms < thr:
                    floor = 0.995 * floor + 0.005 * rms
            thr = max(300.0, (floor if floor is not None else 100.0) * 3.0)
            speaking = rms > thr

            level = min(1.0, rms / 6000.0)
            with self._levels_lock:
                self._levels.append(round(level, 3))
            self.tel["mic_level"] = round(level, 3)
            self.tel["mic_status"] = "listening" if speaking else "connected"

            if speaking:
                last_activity = now

            if rec.AcceptWaveform(data):
                res = rec.Result()
                self._handle_result(res, last_activity, strict)
                partial_norm = ""
                seg_start = None
                self.tel["voice_partial"] = ""
                continue

            p = normalize_text(json.loads(rec.PartialResult()).get("partial", ""))
            if p != partial_norm:
                partial_norm = p
                if p:
                    last_activity = now          # words are still arriving
                    if seg_start is None:
                        seg_start = now
                self.tel["voice_partial"] = p

            if not partial_norm:
                seg_start = None
                continue

            if self.matcher.is_proper_prefix(partial_norm):
                wait = self.prefix_finalize_s
            else:
                wait = self.fast_finalize_s

            ended = (now - last_activity) >= wait and not speaking
            too_long = seg_start is not None and (now - seg_start) >= self.max_segment_s
            if ended or too_long:
                res = rec.FinalResult()
                self._handle_result(res, last_activity, strict)
                partial_norm = ""
                seg_start = None
                self.tel["voice_partial"] = ""

    # -- results ------------------------------------------------------

    def _handle_result(self, raw, activity_t, strict):
        try:
            data = json.loads(raw)
        except Exception:
            return
        text = normalize_text(data.get("text", ""))
        if not text:
            return

        words = data.get("result") or []
        confs = [float(w.get("conf", 1.0)) for w in words if isinstance(w, dict)]
        conf = (sum(confs) / len(confs)) if confs else 1.0

        self.seq += 1
        self._set(voice=text, voice_seq=self.seq, voice_command="", voice_ok=None)

        if "unk" in text.split():
            self.log(f"[VOICE] Heard: '{text}' (contains unrecognised speech; ignored)")
            return

        m = self.matcher.match(text, strict=strict)
        if m is None:
            self.log(f"[VOICE] Heard: '{text}' (not a command)")
            return

        if conf < self.min_conf:
            self.log(f"[VOICE] Rejected '{text}' (confidence {conf:.2f} < {self.min_conf:.2f}).")
            return

        now = self.clock()
        last = self._last_fired.get(m.key)
        if last is not None and (now - last) <= self.cooldown_s:
            self.log(f"[VOICE] '{m.key}' suppressed (repeat within {self.cooldown_s}s cooldown).")
            return

        self.log(f"[VOICE] Recognized: {text}")
        try:
            ok = bool(self._execute(m.key))
        except Exception as e:
            ok = False
            self.log(f"[VOICE] ERROR: executing {m.key} raised {type(e).__name__}: {e}")
        self._last_fired[m.key] = self.clock()
        latency_ms = max(0.0, (self.clock() - activity_t) * 1000.0)
        self._set(voice_command=m.key, voice_ok=ok, voice_latency_ms=round(latency_ms, 1))
        self.log(f"[VOICE] Command {m.key} {'OK' if ok else 'FAILED'} "
                 f"(conf {conf:.2f}, {latency_ms:.0f} ms after speech end)")


# ---------------------------------------------------------------------
# Command-line diagnostics (no cv2 / pyautogui needed)
# ---------------------------------------------------------------------

def _cli():
    ap = argparse.ArgumentParser(description="Voice engine diagnostics")
    ap.add_argument("--list-devices", action="store_true", help="list microphones")
    ap.add_argument("--test-mic", action="store_true", help="show live microphone level for 6 s")
    ap.add_argument("--live", action="store_true",
                    help="dry run: recognise and print matches WITHOUT executing anything")
    ap.add_argument("--model", default=os.environ.get("VOSK_MODEL_PATH") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "models", "vosk-model-small-en-us-0.15"))
    ap.add_argument("--mic", type=int, default=None)
    args = ap.parse_args()

    if args.list_devices:
        for idx, name, rate, default in list_input_devices():
            print(f"{idx:3d}  {name}  ({rate} Hz){'  <- default' if default else ''}")
        return

    if args.test_mic:
        s = PyAudioStream(args.mic)
        print(f"Microphone: {s.name} @ {s.rate} Hz. Speak now...")
        t_end = time.time() + 6
        try:
            while time.time() < t_end:
                r = block_rms(s.read())
                print(f"\r{r:7.0f} " + "#" * int(min(60, r / 100)) + " " * 60, end="", flush=True)
        finally:
            s.close()
        print()
        return

    if args.live:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "commands.json")
        with open(path, "r", encoding="utf-8") as f:
            commands = json.load(f)
        tel = {}
        stop = threading.Event()
        eng = VoiceEngine(model_path=args.model, commands=commands,
                          execute=lambda k: (print(f"   -> would execute {k}"), True)[1],
                          telemetry=tel, stop_event=stop, mic_index=args.mic,
                          use_grammar=os.environ.get("VM_VOICE_GRAMMAR", "1") != "0",
                          min_conf=float(os.environ.get("VM_VOICE_MIN_CONF", "0.5")))
        eng.start()
        print("Dry-run voice test. Say commands; nothing will be executed. Ctrl+C to quit.")
        try:
            while True:
                time.sleep(0.5)
                if tel.get("voice_error"):
                    print("ERROR:", tel["voice_error"])
        except KeyboardInterrupt:
            pass
        finally:
            eng.stop()
        return

    ap.print_help()


if __name__ == "__main__":
    _cli()
