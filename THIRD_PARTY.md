# What comes from others

| What | From | Licence | In this repository? |
|---|---|---|---|
| X2 Ultra body: MuJoCo model and meshes (`X2_URDF-v1.3.0`) | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf), commit `575cc6b` | Mulan PSL v2, [text](LICENSES/MulanPSL-2.0.txt) | No. `x2_piano.setup_model` downloads them and changes them on your computer |
| OmniHand 2025 and its wrist: URDF and meshes (`X2_URDF-v1.4.0`) | same | same | No, same |
| MuJoCo, NumPy, SciPy, Gymnasium, trimesh, fast-simplification | PyPI | Apache-2.0, BSD, MIT | No |

If you pass on the built files (`x2_piano/assets`), keep the Mulan licence text with them and say that they were changed.

Made here: the keyboard (drawn from tape measurements of a Yamaha PSR-E373; not made or approved by Yamaha), the hand measurements, the
Jingle Bells arrangement and motion. The tune (J. Pierpont, 1857) is in the public domain. X2, OmniHand and AgiBot are names of AgiBot.

All of that, and the code, is under the Apache License 2.0, [text](LICENSE). AgiBot's files stay under their own licence, also after our changes.
