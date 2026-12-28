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
joint_targets = env.target.copy()             # 34 joint angles in radians, order as below
env.step(env.to_action(joint_targets))        # one step is 1/50 s
```

Does your model give wrist poses instead of arm angles? `WristToArm` turns them into arm angles:

```python
arms = WristToArm(env.m)
right_position, right_quaternion = arms.pose("right", joint_targets)     # where the wrists are now
left_position, left_quaternion = arms.pose("left", joint_targets)

right_position[2] += 0.02                                                # raise the right wrist 2 cm

joint_targets = arms.solve(joint_targets,                                # finger angles stay as they are
                           right=(right_position, right_quaternion),
                           left=(left_position, left_quaternion))
env.step(env.to_action(joint_targets))
```

- **Wrist pose:** each wrist has a position and a quaternion. The position is in metres: x forward, y to the robot's left, z up, from the floor below the
  pelvis. The quaternion is the wrist's rotation, which way the hand points, as w, x, y, z.
  Both belong to the robot's last arm link (`right_wrist`, `left_wrist` in the model); if your model's wrist has other axes, convert first.
- **Only one arm?** Leave the other side out and its angles stay as they are.
- **Rate:** each `env.step()` takes one set of targets and moves the simulation 1/50 s forward, so send 50 a second of simulated time. If your model
  is slower, blend between its outputs.
- **Speed limit:** targets move at most 3 rad/s for the arms, 180 deg/s for the fingers and 112 deg/s for the thumb. A bigger jump takes several steps.
  `limit_speed=False` switches this off.
- **Without `env`:** you can load `x2_piano/assets/x2_piano.xml` in MuJoCo directly. Then neither the rate nor the speed limit applies.

### The 34 joints

`joint_targets` is the angle each motor-driven joint of both arms and hands should move to, in radians. This is what a model has to output:

![The arms and hands with every joint labelled by its position in joint_targets](docs/joints.png)

| Positions | Part | Joints, in order |
|---|---|---|
| `joint_targets[0:7]` | right arm (7) | shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist yaw, wrist pitch, wrist roll |
| `joint_targets[7:17]` | right hand (10) | thumb roll, thumb sideways, thumb bend, index sideways, index bend, middle bend, ring sideways, ring bend, little finger sideways, little finger bend |
| `joint_targets[17:24]` | left arm (7) | same order as the right arm |
| `joint_targets[24:34]` | left hand (10) | same order as the right hand |

- **Not in the list:** each hand has 6 more joints without a motor. They follow the others through the finger linkage. Legs and head are fixed.
- **Waist:** `X2PianoEnv(..., waist=True)` adds yaw, pitch and roll at the end (`34:37`).
- **Left and right are mirrored:** the arms' roll and yaw joints, and most thumb and sideways finger joints, have opposite signs.
- **Names in code:** `x2_piano.robot.JOINTS`, in the same order.
- **On the real robot:** the arms take these angles as they are; the hands need `x2_piano.real_hand.to_robot` first. `env.to_action` is only for the
  simulation. See [docs/INTERFACE.md](docs/INTERFACE.md).

## More

- [docs/INTERFACE.md](docs/INTERFACE.md): joint order, units, gains, limits, and what the real robot does that the simulation does not
- [docs/MODEL.md](docs/MODEL.md): the piano's measurements and every change we make to AgiBot's model
- [THIRD_PARTY.md](THIRD_PARTY.md): what comes from others, and its licences

## Licence

[Apache License 2.0](LICENSE). The robot files you download from AgiBot are under the Mulan PSL v2.
