"""Names and limits of the X2 upper body with two OmniHand 2025 (O10) hands. The order here is the order of every action in this repo."""
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"
SONG_DIR = Path(__file__).parent / "songs"
HOME_FILE = SONG_DIR / "jingle_bells_motion.npz"
SIDES = ("right", "left")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ARM = {s: [f"{s}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")] for s in SIDES}
HAND = {s: [f"{s}_{s[0].upper()}_{n}_joint" for n in ("thumb_roll", "thumb_abad", "thumb_mcp", "index_abad", "index_pip", "middle_pip",
                                                      "ring_abad", "ring_pip", "pinky_abad", "pinky_pip")] for s in SIDES}
JOINTS = [n for s in SIDES for n in ARM[s] + HAND[s]]          # 34: right arm 0-6, right hand 7-16, left arm 17-23, left hand 24-33
COLUMNS = {"right_arm": slice(0, 7), "right_hand": slice(7, 17), "left_arm": slice(17, 24), "left_hand": slice(24, 34)}
WAIST = ["waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"]             # 34-36 in the version with a free waist

# fastest a target may move, rad/s. Arms: the limit of the controller we use. Hands: single joints ran clean at 180 deg/s (thumb 112) on the real hand.
ARM_SPEED, FINGER_SPEED, THUMB_SPEED, WAIST_SPEED = 3.0, np.radians(180), np.radians(112), 1.0
SPEED = np.array([ARM_SPEED if n in ARM["right"] + ARM["left"] else THUMB_SPEED if "thumb" in n else FINGER_SPEED for n in JOINTS])
CONTROL_HZ = 50
FINGER_FORCE = 5.0             # N at a fingertip, the hand's typical rating
