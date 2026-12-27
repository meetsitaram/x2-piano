# x2-piano

The AgiBot X2's arms and OmniHands at a piano, in MuJoCo, for training. The lower body is fixed, so no whole-body controller is needed: a policy
drives 14 arm joints and 20 hand joints directly.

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

## Train

```python
from x2_piano.env import X2PianoEnv
from x2_piano.songs import notes

env = X2PianoEnv(notes("jingle_bells"))      # X2PianoEnv() gives new random notes at every reset
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

- **Action:** 34 numbers in [-1, 1], one target angle per motor, 50 times a second. `waist=True` adds 3 for the waist.
- **Observation:** joint angles and speeds, current targets, key positions, fingertip positions, and which keys each hand should hold now and in the next 10 steps.
- **Reward:** right keys down, wrong keys up, fingertips near the wanted keys, calm motion. It is only a start: change `reward_parts`.
- **At the end:** `info["score"]` has notes hit, wrong keys, timing and loudness.
- **Without Gymnasium:** load `x2_piano/assets/x2_piano.xml` in MuJoCo directly.
- **Speed:** about 690 steps a second on one CPU core, 14 times real time.
- **GPU:** the model loads in MuJoCo's JAX version (`mjx.put_model`), but stepping and training there are untested. Convex meshes against 61 keys are costly on
  a GPU; you may want to replace the `touch_` meshes with capsules first.

**Your policy starts at the wrist?** `WristToArm` in [wrist.py](x2_piano/wrist.py) turns wrist poses into arm angles, so it can drive the whole upper body:

```python
from x2_piano.wrist import WristToArm
arms = WristToArm(env.m)
q34 = arms.solve(q34, right=(position, quaternion), left=(position, quaternion))     # fingers stay as they are in q34
obs, reward, terminated, truncated, info = env.step(env.to_action(q34))
```

## More

- [docs/INTERFACE.md](docs/INTERFACE.md): joint order, units, gains, limits, and what the real robot does that the simulation does not
- [docs/MODEL.md](docs/MODEL.md): the piano's measurements and every change we make to AgiBot's model
- [THIRD_PARTY.md](THIRD_PARTY.md): licences
