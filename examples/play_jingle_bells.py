"""Plays the saved Jingle Bells motion in the environment, scores it, and can make a video with sound and a GIF.

    python examples/play_jingle_bells.py                      # score only, a few seconds
    python examples/play_jingle_bells.py --video out.mp4      # needs ffmpeg
    python examples/play_jingle_bells.py --gif out.gif
    python examples/play_jingle_bells.py --view               # watch it in MuJoCo's window
"""
import argparse
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from x2_piano.env import X2PianoEnv
from x2_piano.piano import MIDI
from x2_piano.robot import HOME_FILE
from x2_piano.songs import notes


def sound(heard, seconds, rate=44100):
    "a plain piano-like tone for every key that sounded; faster key = louder"
    x = np.zeros(int(seconds * rate) + rate)
    for h in heard:
        t = np.arange(int((min(h.off, seconds) - h.on + 0.25) * rate)) / rate
        f = 440 * 2 ** ((MIDI[h.key] - 69) / 12)
        tone = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (1.6 + 0.9 * k)) / k ** 1.4 for k in range(1, 7))
        tone *= np.minimum(1, t / 0.004) * np.clip((t[-1] - t) / 0.2, 0, 1) * np.clip(h.speed / 0.3, 0.2, 1.3)
        i = int(h.on * rate)
        n = min(len(tone), len(x) - i)
        x[i:i + n] += tone[:n]
    return (x[:int(seconds * rate)] / max(1e-9, np.abs(x).max()) * 0.8 * 32767).astype(np.int16)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--video")
    a.add_argument("--gif")
    a.add_argument("--view", action="store_true")
    a.add_argument("--camera", default="front", choices=("front", "hands", "top"))
    a = a.parse_args()
    env = X2PianoEnv(notes("jingle_bells"), camera=a.camera)
    motion = np.load(HOME_FILE)["target"]                     # one row every 0.02 s, 34 joint angles in radians
    env.reset(seed=0)
    every, tmp, pipe, viewer = 2, tempfile.TemporaryDirectory(), None, None
    if a.video or a.gif:
        silent = Path(tmp.name) / "silent.mp4"
        w, h = env.size
        pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(50 // every), "-i", "-",
                                 "-pix_fmt", "yuv420p", "-crf", "20", str(silent)], stdin=subprocess.PIPE)
    if a.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.m, env.d)
    began, total = time.time(), 0.0
    for k in range(env.steps):
        _, reward, _, _, info = env.step(env.to_action(motion[min(k, len(motion) - 1)]))
        total += reward
        if pipe and k % every == 0:
            pipe.stdin.write(env.render().tobytes())
        if viewer:
            viewer.sync()
            time.sleep(max(0, began + k * env.dt - time.time()))
    s = info["score"]
    print(f"{s['hit']} of {s['notes']} notes, {s['wrong']} wrong keys, {s['loud_enough']} loud enough, timing within {s['timing_ms']} ms, mean reward {total / env.steps:.2f}")
    if pipe:
        pipe.stdin.close()
        pipe.wait()
        wav = Path(tmp.name) / "sound.wav"
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(44100)
            f.writeframes(sound(env.ear.heard, env.steps * env.dt).tobytes())
        if a.video:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", silent, "-i", wav, "-c:v", "copy", "-c:a", "aac", "-shortest", a.video], check=True)
            print("wrote", a.video)
        if a.gif:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", silent, "-vf", "fps=10,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                            a.gif], check=True)
            print("wrote", a.gif)
    env.close()


if __name__ == "__main__":
    main()
