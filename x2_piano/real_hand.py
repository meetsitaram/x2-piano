"""The real OmniHand takes other numbers than this model's joint angles: its finger angles are not the bend of the finger, and the thumb has offsets.

    degrees = to_robot(q[:, 7:17], "right")        # model radians -> what the hand accepts and reports, degrees, same joint order

Measured on one robot in December 2026 (pinch poses and photos: typically 1 to 3 mm at the fingertips). Another hand can differ: check a few poses first.
"""
import json
from pathlib import Path

import numpy as np

_M = json.loads((Path(__file__).parent / "hand_measured.json").read_text())["robot"]
_SIGN = {"right": np.ones(10), "left": np.array([-1, -1, -1, -1, 1, 1, -1, 1, -1, 1.0])}
LIMITS_DEG = np.array(_M["limits_deg"], float)                # right hand; the left is mirrored with the signs above


def to_robot(q, side):
    fit = _M[side]
    x = np.degrees(np.atleast_2d(q)) * _SIGN[side]            # in the right hand's sense
    out = x.copy()
    for f, j in dict(index=4, middle=5, ring=7, pinky=9).items():
        rep, sim = np.array(_M["finger_table_deg"][f], float).T
        out[:, j] = np.interp(x[:, j], sim, rep) / fit[f"c_{f}"]
    r, s = np.array(_M["thumb_mcp_table_deg"], float).T       # these two tables are in the left hand's sense
    out[:, 2] = np.interp(x[:, 2], -s[::-1] - fit["b_mcp"], -r[::-1])
    r, s = np.array(_M["thumb_roll_table_deg"], float).T
    out[:, 0] = -np.interp(-x[:, 0] - fit["b_roll"], s, r)
    out[:, 1] = x[:, 1] + fit["b_abad"]
    return out * _SIGN[side]
