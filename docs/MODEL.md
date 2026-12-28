# The model, and every change to AgiBot's files

`python -m x2_piano.setup_model` makes all of this from the original files. The code is one file: [setup_model.py](../x2_piano/setup_model.py).

## Robot

| Change | Why |
|---|---|
| Pelvis, legs and head have no joints | the lower body is frozen, no balance controller is needed |
| Waist fixed, or free in `x2_piano_waist.xml` | free gives more reach. On a real standing robot the waist belongs to the balance controller. Its gains here are guesses |
| Body from release v1.3.0 (original X2 Ultra), hand and hand wrist from v1.4.0 | v1.4.0 is the only release with the OmniHand; our robot is the original one |
| Palm added to the wrist link, mesh and weight (0.159 kg) | the two are bolted together |
| Thumb roll axis not turned by 75 degrees | AgiBot's v1.4.0 file turns it; AgiBot's own hand SDK does not, and neither does the real hand |
| Thumb sideways zero moved by 5 degrees | fits the real hand in pinch poses |
| Outer finger joints follow a measured curve, stiffly | the file has a fixed ratio, the real linkage is not linear |
| Motor inertia, a few joint ranges, position motors with the gains we play with | see [INTERFACE.md](INTERFACE.md) |
| Motors carry the weight of arms and hands | the real controller does the same |
| Small extra inertia and damping on finger joints; finger motor strength 3 Nm | for a stable simulation; not measured |
| Two sets of meshes: `see_` to look at, `touch_` for contacts (convex, 32 to 96 corners) | speed |
| The head's contact shape is a capsule instead of a cylinder | MuJoCo's JAX version cannot do cylinder against mesh |
| Contacts switched off: torso with shoulder shell, palm with the links inside it | their convex shapes overlap although the real parts do not touch |

## Keyboard

61 keys, C2 to C7, drawn from scratch in [piano.py](../x2_piano/piano.py) and sized like a Yamaha PSR-E373. The code calls keys `c4`, `cs4` (C sharp 4), and so on.

| | Value | How we know |
|---|---|---|
| Width of a white key, middle to middle | 23.0 mm | measured |
| White key in front of the black keys | 47.5 mm | measured |
| Travel at the front edge | 10 mm | read from a photo |
| Size and exact place of the black keys | 10.5 mm wide | usual sizes, **not measured** |
| Force to press | 0.5 N at the top, 0.9 N at the bottom | **assumed** |
| Depth at which a note sounds | 7 mm | **assumed** |
| Place | front edge 376 mm in front of the pelvis, key tops 772 mm above the floor, F sharp 4 in front of the chest | as our robot plays it |

Frame: x forward, y to the robot's left, z up, origin on the floor below the pelvis. High notes are at the robot's right.
A note starts when a key passes 7 mm and ends when it has come back above 4 mm. Its loudness is the key's speed at 7 mm.
