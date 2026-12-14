import numpy as np
import sounddevice as sd

print("Recording 3 seconds from BlackHole. Keep the radio playing...")
try:
    info = sd.query_devices("BlackHole", "input")
    sr = int(info["default_samplerate"])
    ch = max(1, min(2, int(info["max_input_channels"])))
    data = sd.rec(sr * 3, samplerate=sr, channels=ch, device="BlackHole")
    sd.wait()
    level = float(np.abs(data).max())
    print(f"Device: {info['name']}")
    print(f"Loudest level: {level:.4f}")
    if level < 0.001:
        print("RESULT: silence. No sound is reaching BlackHole.")
        print("Check: headphones off, Sound > Output set to Multi-Output Device,")
        print("Terminal allowed under Privacy & Security > Microphone.")
    else:
        print("RESULT: sound is arriving at BlackHole.")
except Exception as e:
    print("Problem:", e)
