#!/usr/bin/env python3
"""
hexbox3.py - whole phrases, English-only sounds, words alongside.

What's new compared with hexbox2.py:
  * Cuts audio at the pauses between speech (Silero VAD) instead of on a timer,
    so words are no longer sliced in half.
  * Masks the phoneme model so it can only choose English sounds. Tone-number
    slips (a5, ti5...) can't happen any more. The raw, unmasked reading is still
    logged so you can compare.

Setup (one extra install):
  python3.12 -m pip install silero-vad

Examples:
  python3.12 hexbox3.py --device 0 --label "7.100 MHz LSB"
  python3.12 hexbox3.py --file speech.wav
  python3.12 hexbox3.py --device 0 --vad-threshold 0.3   (more sensitive to weak signals)
  python3.12 hexbox3.py --device 0 --show-raw            (also print the unmasked reading)
  python3.12 hexbox3.py --device 0 --no-mask             (let it use any sound it knows)
"""
import argparse
import collections
import csv
import datetime
import os
import queue
import re
import sys
from math import gcd

import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForCTC, AutoProcessor, pipeline

PHONEME_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
WORD_MODEL = "openai/whisper-base.en"
WORD_MODEL_MULTI = "openai/whisper-small"  # any language, detected automatically
SR = 16000
WIN = 512                 # Silero VAD wants 512-sample windows at 16 kHz
WIN_S = WIN / SR

# Characters an English phoneme may be made of. A model symbol is allowed only
# if every character in it is in this set (so "dʒ", "oʊ", "ɜː" pass; "a5" doesn't).
ENGLISH_CHARS = set(
    "pbtdkgɡfvθðszʃʒhmnŋlɹrwjɾʔɫ"
    "aæɑɒɔəɚɛɜɝɪʊʌɐeiouᵻ"
    "ːʰ "
)


def to_16k(audio, sr):
    if sr == SR:
        return audio.astype("float32")
    g = gcd(SR, sr)
    return resample_poly(audio, SR // g, sr // g).astype("float32")


# ---------- audio sources: both yield 512-sample windows at 16 kHz ----------

def live_windows(device):
    import sounddevice as sd

    info = sd.query_devices(device, "input")
    sr = int(info["default_samplerate"])
    ch = max(1, min(2, int(info["max_input_channels"])))
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata.mean(axis=1).copy())

    print(f"Listening on: {info['name']} ({sr} Hz, {ch} ch)")
    with sd.InputStream(device=device, channels=ch, samplerate=sr, callback=callback):
        native = np.zeros(0, dtype="float32")
        buf16 = np.zeros(0, dtype="float32")
        while True:
            native = np.concatenate([native, q.get()])
            if len(native) >= sr // 2:
                buf16 = np.concatenate([buf16, to_16k(native, sr)])
                native = np.zeros(0, dtype="float32")
            while len(buf16) >= WIN:
                yield buf16[:WIN].copy()
                buf16 = buf16[WIN:]


def file_windows(path):
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = to_16k(audio, sr)
    for i in range(0, len(audio) - WIN + 1, WIN):
        yield audio[i : i + WIN].copy()


# ---------- cut the stream into phrases at the pauses ----------

def speech_segments(windows, vad, thr, silence_s, min_s, max_s):
    preroll = collections.deque(maxlen=int(0.3 / WIN_S))  # keep a little lead-in
    silence_wins = int(silence_s / WIN_S)
    seg, in_speech, quiet = [], False, 0

    def finish():
        audio = np.concatenate(seg) if seg else np.zeros(0, dtype="float32")
        return audio if len(audio) / SR >= min_s else None

    for w in windows:
        prob = float(vad(torch.from_numpy(w), SR).item())
        if not in_speech:
            preroll.append(w)
            if prob >= thr:
                in_speech, seg, quiet = True, list(preroll), 0
            continue
        seg.append(w)
        quiet = quiet + 1 if prob < thr - 0.15 else 0
        if quiet >= silence_wins or len(seg) * WIN_S >= max_s:
            audio = finish()
            seg, in_speech, quiet = [], False, 0
            preroll.clear()
            vad.reset_states()
            if audio is not None:
                yield audio
    if in_speech:
        audio = finish()
        if audio is not None:
            yield audio


# Phrases Whisper tends to invent when it is given noise or very little speech.
WHISPER_FILLER = (
    "see you in the next video", "thanks for watching", "thank you for watching",
    "please subscribe", "like and subscribe", "thank you.", "subtitles by",
)


def suspicious(words):
    """Return a short reason if the words look like Whisper making things up."""
    tokens = re.findall(r"[a-z']+", words.lower())
    if len(tokens) >= 4 and len(set(tokens)) / len(tokens) < 0.4:
        return "repetition loop"
    low = words.lower()
    if any(p in low for p in WHISPER_FILLER):
        return "stock phrase"
    return ""


def build_english_mask(processor, vocab_size):
    tok = processor.tokenizer
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    for symbol, idx in tok.get_vocab().items():
        if idx < vocab_size and symbol and all(c in ENGLISH_CHARS for c in symbol):
            allowed[idx] = True
    for idx in list(tok.all_special_ids) + [tok.pad_token_id]:
        if idx is not None and idx < vocab_size:
            allowed[idx] = True
    return allowed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--device", default="BlackHole",
                   help="input device: a number, or part of its name (default: BlackHole)")
    p.add_argument("--file", help="analyse an audio file instead of live input")
    p.add_argument("--vad-threshold", type=float, default=0.5,
                   help="speech sensitivity, 0 to 1; lower catches weaker signals")
    p.add_argument("--silence-s", type=float, default=0.5,
                   help="pause length that ends a phrase (s)")
    p.add_argument("--min-s", type=float, default=0.6, help="shortest phrase kept (s)")
    p.add_argument("--max-s", type=float, default=12.0, help="longest phrase before a forced cut (s)")
    p.add_argument("--min-conf", type=float, default=0.6,
                   help="hide phrases below this confidence, 0 to 1")
    p.add_argument("--show-all", action="store_true", help="no confidence filter")
    p.add_argument("--no-mask", action="store_true", help="allow all sounds, not just English")
    p.add_argument("--show-raw", action="store_true", help="also print the unmasked reading")
    p.add_argument("--no-words", action="store_true", help="phonemes only")
    p.add_argument("--multilingual", action="store_true",
                   help="words in any language (Whisper small, detects the language)")
    p.add_argument("--no-audio", action="store_true", help="don't save audio")
    p.add_argument("--label", default="", help="note for the log, e.g. freq/mode")
    p.add_argument("--out", default="hexbox3_log.csv")
    p.add_argument("--audio-dir", default="hexbox_audio")
    args = p.parse_args()
    if isinstance(args.device, str) and args.device.isdigit():
        args.device = int(args.device)

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    if args.show_all:
        args.min_conf = 0.0

    from silero_vad import load_silero_vad
    vad = load_silero_vad()

    print("Loading models (first run downloads any that are missing)...")
    processor = AutoProcessor.from_pretrained(PHONEME_MODEL)
    model = AutoModelForCTC.from_pretrained(PHONEME_MODEL).eval()
    vocab_size = model.config.vocab_size
    pad_id = processor.tokenizer.pad_token_id

    allowed = build_english_mask(processor, vocab_size)
    if args.no_mask:
        allowed[:] = True
    else:
        print(f"English mask: keeping {int(allowed.sum())} of {vocab_size} symbols.")
        if int(allowed.sum()) < 20:
            print("Warning: very few symbols kept. Try --no-mask.")

    asr = None
    if not args.no_words:
        word_model = WORD_MODEL_MULTI if args.multilingual else WORD_MODEL
        asr = pipeline("automatic-speech-recognition", model=word_model)

    if not args.no_audio:
        import soundfile as sf
        os.makedirs(args.audio_dir, exist_ok=True)

    windows = file_windows(args.file) if args.file else live_windows(args.device)
    segments = speech_segments(windows, vad, args.vad_threshold,
                               args.silence_s, args.min_s, args.max_s)

    print("Ready. Press Ctrl+C to stop.\n")

    with open(args.out, "a", newline="") as f:
        log = csv.writer(f)
        if f.tell() == 0:
            log.writerow(["time", "label", "seconds", "rms", "confidence", "words",
                          "phonemes_english", "phonemes_raw", "audio_file"])
        try:
            for chunk in segments:
                rms = float(np.sqrt(np.mean(chunk**2)))

                inputs = processor(chunk, sampling_rate=SR, return_tensors="pt")
                with torch.no_grad():
                    logits = model(inputs.input_values).logits

                # raw reading: whatever the model likes best
                raw_ids = logits.argmax(dim=-1)
                raw_text = processor.batch_decode(raw_ids)[0].strip()

                # English-only reading: disallowed symbols can't be chosen
                masked = logits.masked_fill(~allowed, -1e9)
                ids = masked.argmax(dim=-1)
                text = processor.batch_decode(ids)[0].strip()

                # confidence uses the model's ORIGINAL probabilities for the
                # symbols that were chosen, so a forced pick lowers the score
                probs = torch.softmax(logits, dim=-1)
                chosen_p = probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                speechy = ids != pad_id
                conf = float(chosen_p[speechy].mean()) if speechy.any() else 0.0

                if not text or conf < args.min_conf:
                    continue

                words = ""
                if asr is not None:
                    secs = len(chunk) / SR
                    words = asr(
                        {"raw": chunk, "sampling_rate": SR},
                        generate_kwargs={"max_new_tokens": max(8, int(secs * 6)),
                                         "no_repeat_ngram_size": 3},
                    )["text"].strip()
                    reason = suspicious(words)
                    if reason:
                        words = words[:120] + f"  [probable Whisper hallucination: {reason}]"

                now = datetime.datetime.now()
                audio_file = ""
                if not args.no_audio:
                    audio_file = os.path.join(
                        args.audio_dir, now.strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".wav")
                    sf.write(audio_file, chunk, SR)

                stamp = now.isoformat(timespec="seconds")
                print(f"[{stamp}] {len(chunk)/SR:.1f}s conf={conf:.2f} rms={rms:.3f}")
                if asr is not None:
                    print(f"  words:   {words}")
                label_txt = "sounds: " if args.no_mask else "english:"
                print(f"  {label_txt} {text}")
                if args.show_raw:
                    print(f"  raw:     {raw_text}")
                print()
                log.writerow([stamp, args.label, round(len(chunk) / SR, 2),
                              round(rms, 4), round(conf, 3), words, text,
                              raw_text, audio_file])
                f.flush()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    sys.exit(main())
