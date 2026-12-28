# x2-piano

The AgiBot X2's arms and OmniHands at a piano, in MuJoCo. The lower body is fixed, so no whole-body controller is needed: you
drive the 14 arm joints and 20 hand joints directly.

![The X2 plays Jingle Bells in simulation](docs/jingle_bells.gif)

*Jingle Bells, played from a saved motion: 113 of 113 notes, no wrong keys.* The robot is simulated; this motion has not been tried on the real one.

## Setup

You need Python 3.10 or newer, about 300 MB of disk, and `ffmpeg` if you want videos. No GPU needed.

```bash
git clone <this repository> x2-piano && cd x2-piano
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

Then get the robot. This downloads the X2 and OmniHand files (106 MB) from [AgiBot's public GitHub](https://github.com/AgibotTech/agibot_x2_urdf),
checks them, applies our changes and writes the models to `x2_piano/assets`:

```bash
python -m x2_piano.setup_model
```

Already have a clone of AgiBot's repository? Use it with `--source PATH`. It must be at commit `575cc6b988f976c23550e0db85aa1e5475d3652d`.

Check that everything works (under a minute):

```bash
pytest
```

## Play Jingle Bells

```bash
python examples/play_jingle_bells.py                    # plays and scores it
python examples/play_jingle_bells.py --view             # watch it
python examples/play_jingle_bells.py --video song.mp4   # video with sound
```

On a computer without a screen, put `MUJOCO_GL=egl` in front of the video command. On a Mac, `--view` needs `mjpython` instead of `python`.

It should say `113 of 113 notes, 0 wrong keys`. This one song tests the whole chain: notes, joint targets, physics, keys, score.

## Send your own motions

```python
from x2_piano.env import X2PianoEnv
from x2_piano.songs import notes
from x2_piano.wrist import WristToArm

env = X2PianoEnv(notes("jingle_bells"))
env.reset()
q34 = env.target.copy()                       # 34 joint angles in radians, order in docs/INTERFACE.md
env.step(env.to_action(q34))                  # one step is 1/50 s

arms = WristToArm(env.m)                      # or give wrist poses and get the arm angles
position, quaternion = arms.pose("right", q34)
position[2] += 0.02                           # right wrist 2 cm up
q34 = arms.solve(q34, right=(position, quaternion), left=arms.pose("left", q34))     # fingers stay as they are in q34
env.step(env.to_action(q34))
```

You can also load `x2_piano/assets/x2_piano.xml` in MuJoCo directly.

## More

- [docs/INTERFACE.md](docs/INTERFACE.md): joint order, units, gains, limits, and what the real robot does that the simulation does not
- [docs/MODEL.md](docs/MODEL.md): the piano's measurements and every change we make to AgiBot's model
- [THIRD_PARTY.md](THIRD_PARTY.md): what comes from others, and its licences

## Licence

[Apache License 2.0](LICENSE). The robot files you download from AgiBot are under the Mulan PSL v2.
