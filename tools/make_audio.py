"""Build the soundtrack: voice lines placed on the video timeline over a synthesized music bed.

The music is generated here (sine pads + a soft arpeggio), so it has no copyright issues.
Output: build/video/soundtrack.wav (48 kHz, stereo).
"""
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_video import TIMELINE, TOTAL, LEAD, OUT  # noqa: E402

SR = 48000
N = int(TOTAL * SR) + SR
t = np.arange(N) / SR


def read_wav(path):
    with wave.open(str(path)) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data


def note(name):
    names = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}
    return 440 * 2 ** ((names[name[0]] + 12 * (int(name[1]) - 4)) / 12)


# ---- voice track ----
voice = np.zeros(N, dtype=np.float32)
for key, _, s0, d in TIMELINE:
    clip = read_wav(OUT / f"{key}.wav")
    i = int((s0 + LEAD) * SR)
    voice[i:i + len(clip)] += clip[: N - i]
voice *= 0.92 / np.abs(voice).max()

# ---- music bed: I–V–vi–IV in C major ----
chords = [["C3", "G3", "E4", "C4"], ["G2", "D4", "G3", "B3"], ["A2", "E4", "A3", "C4"], ["F2", "C4", "F3", "A3"]]
bar = TOTAL / 8
pad = np.zeros(N, dtype=np.float32)
arp = np.zeros(N, dtype=np.float32)
for b in range(9):
    notes = [note(n) for n in chords[b % 4]]
    start, end = b * bar, (b + 1) * bar
    env = np.clip((t - start) / 1.2, 0, 1) * np.clip((end + 1.5 - t) / 1.5, 0, 1)  # slow attack, overlap release
    for f in notes:
        for detune in (-0.25, 0.25):  # two slightly detuned sines = warm chorus
            pad += (env * (np.sin(2 * np.pi * (f + detune) * t) + 0.25 * np.sin(4 * np.pi * (f + detune) * t))
                    ).astype(np.float32)
    # arpeggio: eighth notes over the chord, one octave up, soft exponential decay
    step = bar / 16
    seq = [notes[1], notes[2], notes[3], notes[2]]
    for k in range(16):
        s = start + k * step
        i0, i1 = int(s * SR), int(min(s + 0.9, TOTAL + 1) * SR)
        if i0 >= N:
            break
        tt = t[i0:i1] - s
        f = seq[k % 4] * 2
        arp[i0:i1] += (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 5.5)).astype(np.float32)
pad /= np.abs(pad).max()
arp /= np.abs(arp).max()
music = 0.75 * pad + 0.28 * arp
# gentle low-pass (one-pole filter, applied twice) to soften the synth
for _ in range(2):
    music = lfilter([0.18], [1, -0.82], music).astype(np.float32)
music /= np.abs(music).max()

# ducking: music drops while the voice is speaking (smoothed envelope)
env_v = np.convolve(np.abs(voice), np.ones(SR // 10) / (SR // 10), mode="same")
duck = 1 - 0.6 * np.clip(env_v / 0.04, 0, 1)
duck = np.convolve(duck, np.ones(SR // 5) / (SR // 5), mode="same")
fade = np.clip(t / 1.5, 0, 1) * np.clip((TOTAL - t) / 2.5, 0, 1)
music = music * 0.22 * duck * fade

mix = voice + music
mix *= 0.95 / np.abs(mix).max()
stereo = np.stack([mix, mix], axis=1)
with wave.open(str(OUT / "soundtrack.wav"), "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((stereo[: int(TOTAL * SR)] * 32767).astype(np.int16).tobytes())
print("soundtrack ->", OUT / "soundtrack.wav", f"({TOTAL:.1f}s)")

# Final step: put the soundtrack on the rendered video (if make_video.py already ran)
video = OUT / "video.mp4"
if video.exists():
    import subprocess
    import imageio_ffmpeg
    final = OUT / "energy_forecasting_video.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video),
                    "-i", str(OUT / "soundtrack.wav"), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print("final video ->", final)
