[README.md](https://github.com/user-attachments/files/36323668/README.md)
# hexbox

A small Python tool that listens to radio audio, cuts it into spoken phrases, and writes out what it hears twice: as raw phonetic sounds, and as words. It is a software take on a ghost box or "spirit phone", built for experiments with auditory pareidolia and EVP-style listening.

The point of showing both readings side by side is that they behave differently. The phoneme model has no language model on top, so it reports sounds. The word model has a strong language model, so it will happily supply meaning where the sound has little. The gap between the two is the interesting part.

**Status:** early prototype. Developed and tested on macOS with BlackHole, using audio from a browser-based WebSDR.

## What it does

`hexbox3.py` runs this pipeline on a live audio input (or an audio file):

1. **Capture.** Reads from an input device and resamples to 16 kHz mono.
2. **Phrase detection.** Silero VAD cuts the stream at the pauses between speech, so each chunk is a whole phrase rather than a fixed-length slice.
3. **Phonemes.** Each phrase goes through a wav2vec2 phoneme model (`facebook/wav2vec2-lv-60-espeak-cv-ft`), which outputs espeak-style IPA symbols with no word-level language model.
4. **English mask.** By default the phoneme model may only choose English-compatible symbols (149 of its 392). The unmasked reading is logged too.
5. **Confidence.** Each phrase gets a score from 0 to 1: the model's original probability for the symbols it chose, averaged over the non-blank frames. A forced pick lowers the score. Phrases below the threshold are hidden.
6. **Words.** Phrases that pass are also transcribed with Whisper (`whisper-base.en` by default, or `whisper-small` with `--multilingual`). Output length is capped to the phrase length and repeated phrases are blocked. Repetition loops and stock phrases that Whisper tends to invent on noise are flagged in the output.
7. **Logging.** Results are printed, appended to a CSV, and the audio of each shown phrase is saved as a wav file so you can listen back.

## Files

- `hexbox3.py`: the main script.
- `levelcheck.py`: records 3 seconds from BlackHole and tells you whether any sound is arriving.
- `hexbox.py`, `hexbox2.py`: earlier versions, kept for reference if present.

## Requirements

- Python 3.12 (tested). Very new Python versions may not have PyTorch builds yet.
- A virtual audio device if you want to listen to a browser tab: BlackHole 2ch on macOS, VB-Cable on Windows (Windows untested).
- About 2 GB of free disk space for the models, which download automatically on first run.

```
python3.12 -m pip install -r requirements.txt
```

## Routing radio audio into the script (macOS)

The script can't listen to a browser directly, so the sound goes through a virtual cable.

1. Install **BlackHole 2ch**, then restart the Mac.
2. Open **Audio MIDI Setup**, click **+**, choose **Create Multi-Output Device**, and tick your speakers and **BlackHole 2ch**. Make the speakers the primary device and switch drift correction on for BlackHole.
3. In **System Settings → Sound → Output**, choose the Multi-Output Device.
4. Play your audio source in the browser. You should hear it from the speakers, and BlackHole receives a copy.
5. Allow Terminal under **Privacy & Security → Microphone**.

Connecting Bluetooth headphones can silently switch the output away from the Multi-Output Device. If nothing arrives, check this first.

## Usage

```
python3.12 hexbox3.py --label "7.100 MHz LSB"
```

By default it listens to the input device whose name contains "BlackHole". Other examples:

```
python3.12 hexbox3.py --list-devices
python3.12 hexbox3.py --device 0
python3.12 hexbox3.py --file speech.wav
python3.12 hexbox3.py --no-mask --multilingual
python3.12 hexbox3.py --vad-threshold 0.3 --show-all --show-raw
```

Stop with Ctrl+C.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--device` | `BlackHole` | Input device, by number or part of its name |
| `--list-devices` | | Print available devices and exit |
| `--file` | | Analyse an audio file instead of live input (wav or flac work best) |
| `--vad-threshold` | 0.5 | Speech sensitivity from 0 to 1. Lower catches weaker signals but lets more noise through |
| `--silence-s` | 0.5 | Length of pause that ends a phrase, in seconds |
| `--min-s` | 0.6 | Shortest phrase kept, in seconds |
| `--max-s` | 12 | Longest phrase before a forced cut, in seconds |
| `--min-conf` | 0.6 | Hide phrases below this confidence |
| `--show-all` | off | Turn the confidence filter off |
| `--no-mask` | off | Let the phoneme model use any sound it knows, not just English |
| `--show-raw` | off | Also print the unmasked phoneme reading |
| `--no-words` | off | Phonemes only, no Whisper |
| `--multilingual` | off | Use Whisper Small, which detects the language, instead of the English-only model |
| `--no-audio` | off | Don't save audio files |
| `--label` | | Free-text note stored in the log, such as a frequency and mode |
| `--out` | `hexbox3_log.csv` | CSV log file |
| `--audio-dir` | `hexbox_audio` | Folder for saved wav files |

## Output

Each phrase that passes the filters prints like this:

```
[timestamp] 2.3s conf=0.00 rms=0.000
  words:   ...
  english: ...
```

With `--no-mask` the second line is labelled `sounds:` instead, since it is no longer limited to English.

The CSV has these columns: `time`, `label`, `seconds`, `rms`, `confidence`, `words`, `phonemes_english`, `phonemes_raw`, `audio_file`. With `--no-mask`, `phonemes_english` holds the same unmasked reading as `phonemes_raw`.

## Reading the results

- **Trust the sounds more than the words.** Whisper will produce fluent text from very little signal. Lines marked "probable Whisper hallucination" are typically repetition loops or phrases such as "see you in the next video" that it falls back on when given noise.
- **Low confidence means mush.** Phrases around 0.5 are usually fragments or noise. Real, clear speech scores noticeably higher.
- **Non-English audio needs `--no-mask --multilingual`.** The defaults assume English, and the mask will squeeze foreign sounds into English ones. With the mask off, tone-number symbols such as `a5` can appear: these are tonal-language sounds the model is reaching for.
- **Listen back.** Each shown phrase has a matching wav file in `hexbox_audio`, named by timestamp.
- **Pure static produces nothing.** The voice detector doesn't trigger on noise with no speech-like shape, and the phoneme model outputs blanks.

## Troubleshooting

- **Nothing is printed.** Run `python3.12 levelcheck.py` while audio is playing. If it reports silence, sound isn't reaching BlackHole: check the output device, that headphones aren't taking over, and the microphone permission. If sound is arriving, try `--vad-threshold 0.3`.
- **"Listening on" shows your headphones or microphone.** The default device wasn't found by name. Use `--list-devices` and pass `--device` with the BlackHole number.
- **"Not an input device".** The number you passed belongs to an output-only device such as the Multi-Output Device. Device numbers change when headphones connect or disconnect.
- **First run is slow.** The models are downloading (about 2 GB in total).

## Limitations

- English-first defaults; other languages need the flags above.
- Phrase detection can miss weak or heavily distorted speech, and short noisy transmissions are hard for Whisper.
- Tuning is manual: you tune the audio source yourself and set `--label` to record where you were.
- Not tested on Windows or Linux.

## Privacy and responsible use

Saved audio and logs may contain other people's radio traffic. Don't commit them to a public repository (the included `.gitignore` excludes them), and check the rules where you live on listening to and sharing radio communications. If you use a public WebSDR, be considerate of the operator's server.

## Credits

Built with these open projects, each under its own licence:

- [wav2vec2 phoneme model](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) (Meta AI) via Hugging Face Transformers
- [Whisper](https://github.com/openai/whisper) (OpenAI)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [BlackHole](https://existential.audio/blackhole/) for audio routing on macOS

Developed with help from Claude (Anthropic).

## Licence

Not yet chosen.
