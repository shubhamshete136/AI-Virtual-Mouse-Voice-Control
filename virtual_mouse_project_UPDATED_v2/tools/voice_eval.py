"""
Repeatable voice accuracy test for the Virtual Mouse voice engine.

It feeds audio through the SAME pipeline the app uses (Vosk grammar built from
commands.json -> normalised text -> strict whole-phrase PhraseMatcher ->
confidence gate) but never presses any key or moves the mouse.

Two modes (run from the project folder, with the venv active):

1) Recorded files (repeatable, recommended for comparing settings):
     python tools/voice_eval.py --manifest tools/voice_manifest.csv
   manifest.csv has one line per WAV:  path,expected
     expected = a command key (e.g. LEFT_CLICK)  -> this command must fire
     expected = NONE (or empty)                  -> NOTHING may fire
                                                    (background speech, noise, near-misses)
   WAVs must be 16-bit mono PCM; any sample rate (16 kHz best).

2) Live microphone (you speak, the tool scores it):
     python tools/voice_eval.py --live --reps 3
   You are prompted to say each command (and optionally NONE prompts) --reps times.

Options: --model PATH  --min-conf 0.5  --free-form (disable grammar, for comparison)
         --keys LEFT_CLICK,COPY (subset)  --csv results.csv

Reported: accuracy per command, wrong-command count, missed commands, FALSE
ACTIVATIONS (fired when nothing should), and decode time per utterance.
Nothing here is pre-measured: you get numbers only after you run it.
"""
import argparse
import csv
import json
import os
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import voice_engine as ve  # noqa: E402


def load_commands():
    with open(os.path.join(ROOT, "commands.json"), encoding="utf-8") as f:
        return json.load(f)


def build_recognizer(model, rate, matcher, use_grammar):
    import vosk
    rec = None
    if use_grammar:
        finder = getattr(model, "vosk_model_find_word", None)
        has = (lambda w: finder(w) >= 0) if finder else None
        kept, dropped = matcher.grammar_phrases(has)
        if dropped:
            print("NOTE: not recognisable in grammar mode (word missing from model):", ", ".join(dropped))
        rec = vosk.KaldiRecognizer(model, rate, json.dumps(kept + ["[unk]"]))
    if rec is None:
        rec = vosk.KaldiRecognizer(model, rate)
    rec.SetWords(True)
    return rec


def decide(final_json, matcher, min_conf, strict):
    """Mirror of VoiceEngine._handle_result without side effects."""
    try:
        data = json.loads(final_json)
    except Exception:
        return None, "", 0.0
    text = ve.normalize_text(data.get("text", ""))
    if not text or "unk" in text.split():
        return None, text, 0.0
    words = data.get("result") or []
    confs = [float(w.get("conf", 1.0)) for w in words if isinstance(w, dict)]
    conf = sum(confs) / len(confs) if confs else 1.0
    m = matcher.match(text, strict=strict)
    if m is None or conf < min_conf:
        return None, text, conf
    return m.key, text, conf


def decode_pcm(model, pcm, rate, matcher, args):
    """Decode a whole utterance (bytes of int16 mono) -> (key, text, conf, seconds)."""
    rec = build_recognizer(model, rate, matcher, not args.free_form)
    t0 = time.perf_counter()
    step = int(rate * 0.1) * 2
    for i in range(0, len(pcm), step):
        rec.AcceptWaveform(pcm[i:i + step])
    # append 0.6 s of silence so Vosk endpoints like it does live
    rec.AcceptWaveform(b"\x00\x00" * int(rate * 0.6))
    final = rec.FinalResult()
    dt = time.perf_counter() - t0
    key, text, conf = decide(final, matcher, args.min_conf, strict=not args.free_form)
    return key, text, conf, dt


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{path}: need 16-bit mono PCM WAV")
        return w.readframes(w.getnframes()), w.getframerate()


def record_live(seconds, device=None):
    stream = ve.PyAudioStream(device_index=device, block_ms=100)
    try:
        n = int(seconds / 0.1)
        buf = b"".join(stream.read() for _ in range(n))
        return buf, stream.rate
    finally:
        stream.close()


def report(rows, keys, csv_path=None):
    """rows: list of dict(expected, got, text, conf, dt)"""
    total = len(rows)
    pos = [r for r in rows if r["expected"] != "NONE"]
    neg = [r for r in rows if r["expected"] == "NONE"]
    correct = [r for r in pos if r["got"] == r["expected"]]
    wrong = [r for r in pos if r["got"] and r["got"] != r["expected"]]
    missed = [r for r in pos if not r["got"]]
    false_act = [r for r in neg if r["got"]]
    print("\n================ RESULTS ================")
    print(f"utterances: {total}  (commands: {len(pos)}, should-not-trigger: {len(neg)})")
    if pos:
        print(f"correct command      : {len(correct)}/{len(pos)}  = {100*len(correct)/len(pos):.1f}%")
        print(f"wrong command fired  : {len(wrong)}")
        print(f"missed (nothing)     : {len(missed)}")
    if neg:
        print(f"FALSE ACTIVATIONS    : {len(false_act)}/{len(neg)}  = {100*len(false_act)/len(neg):.1f}%")
    dts = sorted(r["dt"] for r in rows)
    if dts:
        print(f"decode time (s)      : median {dts[len(dts)//2]:.3f}  max {dts[-1]:.3f}")
    if pos:
        print("\nPer command:")
        for k in sorted({r["expected"] for r in pos}):
            sub = [r for r in pos if r["expected"] == k]
            ok = sum(1 for r in sub if r["got"] == k)
            heard = ", ".join(sorted({r["text"] or "-" for r in sub if r["got"] != k})) or ""
            print(f"  {k:<20} {ok}/{len(sub)}" + (f"   misheard as: {heard}" if heard else ""))
    for title, lst in (("Wrong command", wrong), ("Missed", missed), ("False activations", false_act)):
        if lst:
            print(f"\n{title}:")
            for r in lst:
                print(f"  expected={r['expected']:<18} got={r['got'] or '-':<18} heard='{r['text']}' conf={r['conf']:.2f}  {r.get('src','')}")
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source", "expected", "got", "heard", "conf", "decode_s"])
            for r in rows:
                w.writerow([r.get("src", ""), r["expected"], r["got"] or "", r["text"], f"{r['conf']:.3f}", f"{r['dt']:.3f}"])
        print(f"\nper-utterance results written to {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=2.5, help="recording window per live prompt")
    ap.add_argument("--none-prompts", type=int, default=3, help="live: silent/other-speech prompts that must NOT trigger")
    ap.add_argument("--model", default=os.environ.get("VOSK_MODEL_PATH") or os.path.join(ROOT, "models", "vosk-model-small-en-us-0.15"))
    ap.add_argument("--min-conf", type=float, default=float(os.environ.get("VM_VOICE_MIN_CONF", "0.5")))
    ap.add_argument("--free-form", action="store_true")
    ap.add_argument("--keys")
    ap.add_argument("--mic", type=int, default=None)
    ap.add_argument("--csv")
    args = ap.parse_args()
    if not args.manifest and not args.live:
        ap.error("choose --manifest FILE or --live")

    commands = load_commands()
    keys = [k.strip() for k in args.keys.split(",")] if args.keys else list(commands)
    matcher = ve.PhraseMatcher(commands, allowed_keys=set(keys))
    try:
        import vosk
    except ImportError:
        sys.exit("vosk is not installed: pip install vosk")
    if not os.path.isdir(args.model):
        sys.exit(f"Vosk model not found: {args.model}  (set --model or VOSK_MODEL_PATH)")
    vosk.SetLogLevel(-1)
    model = vosk.Model(args.model)
    print(f"model={args.model}  mode={'free-form' if args.free_form else 'grammar'}  min_conf={args.min_conf}")

    rows = []
    if args.manifest:
        base = os.path.dirname(os.path.abspath(args.manifest))
        with open(args.manifest, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                path, _, exp = line.partition(",")
                exp = exp.strip().upper() or "NONE"
                if exp != "NONE" and exp not in commands:
                    sys.exit(f"unknown expected command '{exp}' in manifest line: {line}")
                p = path.strip()
                p = p if os.path.isabs(p) else os.path.join(base, p)
                pcm, rate = read_wav(p)
                key, text, conf, dt = decode_pcm(model, pcm, rate, matcher, args)
                rows.append(dict(expected=exp, got=key, text=text, conf=conf, dt=dt, src=os.path.basename(p)))
    else:
        print("Speak at your normal distance from the microphone. Press Enter, then say the phrase.\n")
        for rep in range(args.reps):
            for k in keys:
                phrase = commands[k][0]
                input(f"[{rep+1}/{args.reps}] say: \"{phrase}\"   (Enter to record {args.seconds}s) ")
                pcm, rate = record_live(args.seconds, args.mic)
                key, text, conf, dt = decode_pcm(model, pcm, rate, matcher, args)
                print(f"    heard: '{text}'  -> {key or 'no command'}  (conf {conf:.2f})")
                rows.append(dict(expected=k, got=key, text=text, conf=conf, dt=dt, src=f"live:{phrase}"))
        for i in range(args.none_prompts):
            input(f"[none {i+1}/{args.none_prompts}] say ordinary sentence (e.g. 'I will copy the notes later') or stay silent  (Enter) ")
            pcm, rate = record_live(args.seconds, args.mic)
            key, text, conf, dt = decode_pcm(model, pcm, rate, matcher, args)
            print(f"    heard: '{text}'  -> {key or 'no command'}")
            rows.append(dict(expected="NONE", got=key, text=text, conf=conf, dt=dt, src="live:none"))
    report(rows, keys, args.csv)


if __name__ == "__main__":
    main()
