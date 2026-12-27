"""The keyboard: 61 keys (C2 .. C7), sized like a Yamaha PSR-E373. Drawn from scratch from tape measurements; metres, robot frame.

Robot frame: x forward, y to the robot's left, z up, origin on the floor under the pelvis. High notes are at -y.
"""
import numpy as np

PC = ["c", "cs", "d", "ds", "e", "f", "fs", "g", "gs", "a", "as", "b"]
KEYS = [f"{PC[n % 12]}{n // 12 - 1}" for n in range(36, 97)]          # "c2" .. "c7", "cs4" is C sharp 4
MIDI = {k: 36 + i for i, k in enumerate(KEYS)}
INDEX = {k: i for i, k in enumerate(KEYS)}
IS_BLACK = np.array(["s" in k for k in KEYS])

# measured on the real keyboard
PITCH = 0.0230                # from one white key to the next
WHITE_FRONT = 0.0475          # length of white key in front of the black keys
WHITE_LEN = 0.140
TRAVEL = 0.010                # at the front edge; read from a photo of a pressed key
# usual sizes, not measured
GAP, WHITE_THICK, BLACK_W, BLACK_H, PIVOT = 0.0010, 0.016, 0.0105, 0.0105, 0.195
BLACK_SHIFT = {"cs": -0.0025, "ds": 0.0025, "fs": -0.0035, "gs": 0.0, "as": 0.0035}      # + towards high notes
# assumed, not measured: spring force at the front edge, and the depth at which the note sounds
FORCE_TOP, FORCE_BOTTOM, MOVING_KG = 0.5, 0.9, 0.018
SOUND_DEPTH, SILENT_DEPTH = 0.007, 0.004         # a note starts at the first, ends when the key has come back up to the second

FRONT_X, KEY_TOP_Z = 0.376, 0.772                # front edge of the white keys, top of the white keys at rest
_white = [k for k in KEYS if "s" not in k]


def key_y(key):
    "world y of the middle of a key (F sharp 4 is in front of the middle of the chest)"
    if "s" not in key:
        return (17.5 - _white.index(key)) * PITCH
    below = key.replace("s", "")
    return key_y(below) - PITCH / 2 - BLACK_SHIFT[key[:2]]


KEY_Y = np.array([key_y(k) for k in KEYS])


def press_point(key):
    "a good place for a fingertip on the key at rest, world xyz"
    b = "s" in key
    return np.array([FRONT_X + (WHITE_FRONT + 0.020 if b else 0.028), key_y(key), KEY_TOP_Z + (BLACK_H if b else 0)])


def depth(q):
    "key joint angles -> how far each key is down at the white keys' front edge, metres"
    return np.asarray(q) * PIVOT


def add_keyboard(spec):
    "adds body 'keyboard' with one hinge 'key_<name>' per key to an MjSpec (which must use radians)"
    import mujoco
    box = mujoco.mjtGeom.mjGEOM_BOX
    root = spec.worldbody.add_body(name="keyboard", pos=[FRONT_X, 0, KEY_TOP_Z])
    k_lin = (FORCE_BOTTOM - FORCE_TOP) / TRAVEL
    I = MOVING_KG * PIVOT ** 2
    stiff = k_lin * PIVOT ** 2
    blacks = {b: key_y(b) for b in KEYS if "s" in b}
    for name in KEYS:
        y, black = key_y(name), "s" in name
        b = root.add_body(name=f"key_{name}", pos=[PIVOT, y, 0])
        b.add_joint(name=f"key_{name}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], limited=True, range=[0, TRAVEL / PIVOT],
                    stiffness=stiff, springref=-FORCE_TOP * PIVOT / stiff, damping=2 * 0.35 * np.sqrt(stiff * I), armature=I,
                    solref_limit=[0.006, 1.0])
        kw = dict(type=box, mass=1e-4, contype=0, conaffinity=1, friction=[0.6, 0.005, 0.0001], solref=[0.006, 1.0],
                  rgba=[0.06, 0.06, 0.07, 1] if black else [0.95, 0.94, 0.90, 1])
        if black:
            x0, x1 = WHITE_FRONT, WHITE_LEN
            b.add_geom(name=f"key_{name}", pos=[(x0 + x1) / 2 - PIVOT, 0, BLACK_H / 2 - 0.004], size=[(x1 - x0) / 2, BLACK_W / 2, BLACK_H / 2 + 0.004], **kw)
            continue
        z = -WHITE_THICK / 2
        b.add_geom(name=f"key_{name}", pos=[WHITE_FRONT / 2 - PIVOT, 0, z], size=[WHITE_FRONT / 2, (PITCH - GAP) / 2, WHITE_THICK / 2], **kw)
        lo, hi = y - (PITCH - GAP) / 2, y + (PITCH - GAP) / 2        # the narrower part between the black keys
        for by in blacks.values():
            if abs(by - y) < PITCH:
                if by < y:
                    lo = max(lo, by + BLACK_W / 2 + GAP)
                else:
                    hi = min(hi, by - BLACK_W / 2 - GAP)
        x0, x1 = WHITE_FRONT, WHITE_LEN
        b.add_geom(name=f"key_{name}_back", pos=[(x0 + x1) / 2 - PIVOT, (lo + hi) / 2 - y, z], size=[(x1 - x0) / 2, (hi - lo) / 2, WHITE_THICK / 2], **kw)
    # the case: 945 x 369 mm; only the front lip can be touched
    dark, front, back, half = [0.07, 0.07, 0.08, 1], -0.016, -0.016 + 0.369, 0.4725
    def case(pos, size, touch=False, rgba=dark):
        root.add_geom(type=box, pos=pos, size=size, contype=0, conaffinity=int(touch), rgba=rgba, mass=0)
    case([-0.009, 0, -0.034], [0.007, half, 0.012], True)
    case([(front + back) / 2, 0, -0.056], [0.1845, half, 0.010])
    rear = WHITE_LEN + 0.002
    case([(rear + back) / 2, 0, -0.012], [(back - rear) / 2, half, 0.036], True)
    for s in (-1, 1):
        case([(front + rear) / 2, s * 0.4440, -0.022], [(rear - front) / 2, 0.0285, 0.026], True)
        case([(rear + back) / 2 + 0.01, s * 0.365, 0.0245], [0.07, 0.09, 0.001], rgba=[0.13, 0.13, 0.14, 1])
    case([(rear + back) / 2, 0, 0.0245], [0.018, 0.06, 0.001], rgba=[0.62, 0.72, 0.75, 1])
    return root
