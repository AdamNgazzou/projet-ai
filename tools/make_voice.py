"""Generate the narration: one neural-voice clip per scene (edge-tts) and their durations.

Output: build/video/<scene>.wav and build/video/durations.json. Run before make_video.py (needs internet).
"""
import asyncio
import json
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from video_script import SCENES, VOICE, RATE  # noqa: E402

OUT = ROOT / "build" / "video"
OUT.mkdir(parents=True, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe()


async def main():
    durations = {}
    for key, text in SCENES:
        mp3 = OUT / f"{key}.mp3"
        for attempt in range(6):  # the free service sometimes drops a request: retry with a pause
            try:
                await edge_tts.Communicate(text, VOICE, rate=RATE).save(str(mp3))
                break
            except Exception as e:
                print("  retry", attempt + 1, type(e).__name__)
                await asyncio.sleep(3 + 3 * attempt)
        else:
            raise SystemExit(f"Text-to-speech failed for scene {key}")
        wav = OUT / f"{key}.wav"
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "48000", "-ac", "1", str(wav)],
                       check=True)
        with wave.open(str(wav)) as w:
            durations[key] = w.getnframes() / w.getframerate()
        print(f"{key:<11} {durations[key]:5.2f}s")
    json.dump(durations, open(OUT / "durations.json", "w"))
    print("total speech", round(sum(durations.values()), 1), "s")


asyncio.run(main())
