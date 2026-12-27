"""Downloads the X2 and OmniHand files from AgiBot's public GitHub, applies our changes and writes the MuJoCo models.

    python -m x2_piano.setup_model                    # download (about 70 MB) and build, once
    python -m x2_piano.setup_model --source FOLDER    # use a clone of github.com/AgibotTech/agibot_x2_urdf instead

Result in x2_piano/assets: x2_piano.xml (waist fixed), x2_piano_waist.xml (waist free), meshes/. Every change to AgiBot's model is made in
this file and listed in docs/MODEL.md.
"""
import argparse
import hashlib
import json
import math
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from . import piano
from .robot import ARM, ASSETS, HAND, HOME_FILE, JOINTS, SIDES, WAIST

HERE = Path(__file__).parent
REPO, COMMIT = "AgibotTech/agibot_x2_urdf", "575cc6b988f976c23550e0db85aa1e5475d3652d"
CACHE = HERE.parent / "downloads" / COMMIT[:10]
BODY, HANDS = "X2_URDF-v1.3.0", "X2_URDF-v1.4.0"             # the original X2 Ultra body; the only release that has the OmniHand
MEASURED = json.loads((HERE / "hand_measured.json").read_text())
MESH, HINGE = mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtJoint.mjJNT_HINGE

#        motor torque, kp, kd, armature, range. Gains: the ones the real arms play with. Range: those we used on the robot where they differ from AgiBot's.
ARMS = dict(shoulder_pitch=(36, 139.5956, 3.108, 0.00884, None), shoulder_roll=(36, 139.5956, 3.108, 0.00884, (-0.061, 2.993)),
            shoulder_yaw=(24, 49.47424, 1.1018, 0.00313299, None), elbow=(24, 148.42272, 3.5415, 0.00313299, None),
            wrist_yaw=(24, 30.9214, 1.4166, 0.00313299, None), wrist_pitch=(4.8, 41.94575, 1.9224, 0.00425, (-0.558, 0.558)),
            wrist_roll=(4.8, 41.94575, 1.9224, 0.00425, (-1.571, 0.724)))                     # ranges of the left arm; the right one is mirrored
WAISTS = dict(waist_yaw=(120, 200.0, 8.0, 0.02907981), waist_pitch=(24, 80.0, 4.0, 0.00313299), waist_roll=(24, 80.0, 4.0, 0.00313299))  # gains not tried on the robot
FINGER = dict(torque=3.0, kp=20.0, kd=1.0, armature=1e-3, damping=0.05)                         # chosen for the simulation


# ------------------------------------------------------------------ AgiBot's files
def fetch(source=None):
    "returns the folder with AgiBot's files; every file is checked against agibot_files.txt"
    want = [l.split("  ") for l in (HERE / "agibot_files.txt").read_text().splitlines()]
    root = Path(source).expanduser() if source else CACHE

    def one(x):
        sha, name = x
        f = root / name
        ok = lambda: f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == sha
        if ok():
            return 0
        if source:
            raise SystemExit(f"{f} is missing or not the version we use: check out commit {COMMIT}")
        f.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}", timeout=60) as r:
            f.write_bytes(r.read())
        if not ok():
            f.unlink()
            raise SystemExit(f"{name}: the download is not the file we expect (checksum)")
        return 1
    with ThreadPoolExecutor(8) as pool:
        n = sum(pool.map(one, want))
    print(f"AgiBot files: {len(want)} checked, {n} downloaded -> {root}")
    return root


# ------------------------------------------------------------------ meshes: a light one to look at, a convex one to touch
def hull(V, n):
    "outer hull with at most n corners; always takes the corner that sticks out most"
    import trimesh
    from scipy.spatial import ConvexHull
    H = V[ConvexHull(V).vertices]
    if len(H) > n:
        keep = list(dict.fromkeys(int((H @ v).argmax()) for v in np.r_[np.eye(3), -np.eye(3)]))
        while len(keep) < n:
            E = ConvexHull(H[keep], qhull_options="QJ").equations
            out = (H @ E[:, :3].T + E[:, 3]).max(1)
            if out.max() < 1e-5:
                break
            keep.append(int(out.argmax()))
        H = H[keep]
    return trimesh.convex.convex_hull(H)


class Meshes:
    def __init__(self, spec, out):
        self.spec, self.out, self.done, self.raw = spec, out, set(), {}
        out.mkdir(parents=True, exist_ok=True)

    def add(self, name, path, kind, size):
        import fast_simplification
        import trimesh
        tag = f"{kind}_{name}"
        if tag not in self.done:
            if path not in self.raw:
                self.raw[path] = trimesh.load(path, process=True)
            V, F = np.asarray(self.raw[path].vertices), np.asarray(self.raw[path].faces)
            if kind == "see":
                if len(F) > size:
                    V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=size)
                t = trimesh.Trimesh(V, F, process=False)
            else:
                t = hull(V, size)
            t.export(self.out / f"{tag}.stl")
            self.spec.add_mesh(name=tag, file=f"{tag}.stl")
            self.done.add(tag)
        return tag


# ------------------------------------------------------------------ small geometry
def vec(s):
    return np.array([float(v) for v in s.split()])


def rot(rpy):
    (sr, sp, sy), (cr, cp, cy) = np.sin(rpy), np.cos(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def inertial(link):
    "mass, centre, inertia matrix about the centre, from a URDF link"
    i = link.find("inertial")
    a = {k: float(v) for k, v in i.find("inertia").attrib.items()}
    I = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]])
    R = rot(vec(i.find("origin").get("rpy", "0 0 0")))
    return float(i.find("mass").get("value")), vec(i.find("origin").get("xyz")), R @ I @ R.T


def set_inertial(body, parts):
    "parts: (mass, centre, inertia) in the body's frame"
    M = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / M
    I = sum(I + m * ((x - c) @ (x - c) * np.eye(3) - np.outer(x - c, x - c)) for m, x, I in parts)
    w, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    body.explicitinertial, body.mass, body.ipos, body.inertia, body.iquat = True, M, c, w, quat(V)


# ------------------------------------------------------------------ the OmniHand
def add_hand(spec, meshes, side, src):
    """AgiBot's OmniHand below the wrist, with our corrections:
    1. the wrist roll link is the one made for this hand (AgiBot's body file has the fist version)
    2. thumb roll axis: not turned by 75 degrees, as in AgiBot's OmniHand SDK and on the real hand
    3. thumb sideways joint: zero moved by 5 degrees to match the real hand
    4. the outer finger joints follow the measured linkage instead of a fixed ratio
    5. meshes collide as their convex hulls; links that sit inside the hollow palm do not touch it"""
    urdf = ET.parse(src / HANDS / "X2-Ultra_omnihand.urdf").getroot()
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = {}
    for j in urdf.findall("joint"):
        joints.setdefault(j.find("parent").get("link"), []).append(j)
    P, wrist, sign = f"{side[0].upper()}_", spec.body(f"{side}_wrist_roll_link"), 1 if side == "left" else -1
    grey = [0.45, 0.46, 0.48, 1]

    def shapes(body, link, pos, R, corners, name):
        for v in link.findall("visual"):
            o, f = v.find("origin"), src / HANDS / "meshes" / Path(v.find("geometry/mesh").get("filename")).name
            p, q = pos + R @ vec(o.get("xyz", "0 0 0")), quat(R @ rot(vec(o.get("rpy", "0 0 0"))))
            body.add_geom(type=MESH, meshname=meshes.add(name, f, "see", 40000), pos=p, quat=q, rgba=grey, group=2, contype=0, conaffinity=0, density=0)
            body.add_geom(type=MESH, meshname=meshes.add(name, f, "touch", corners), pos=p, quat=q, rgba=grey, group=3, density=0)

    for g in list(wrist.geoms):
        spec.delete(g)
    link = links[f"{side}_wrist_roll_link"]
    shapes(wrist, link, np.zeros(3), np.eye(3), 32, f"{side}_wrist_roll")
    mount = next(j for j in joints[f"{side}_wrist_roll_link"] if j.get("name") == P + "palm_joint").find("origin")
    p0, R0 = vec(mount.get("xyz")), rot(vec(mount.get("rpy")))
    palm = links[P + "palm"]
    shapes(wrist, palm, p0, R0, 48, f"{side}_palm")
    m, c, I = inertial(palm)
    set_inertial(wrist, [inertial(link), (m, p0 + R0 @ c, R0 @ I @ R0.T)])

    def grow(parent, body, pos, R):
        for j in joints.get(parent, []):
            o, child, short = j.find("origin"), links[j.find("child").get("link")], j.get("name")[2:].replace("_joint", "")
            xyz, rpy = vec(o.get("xyz", "0 0 0")), vec(o.get("rpy", "0 0 0"))
            if short == "thumb_roll":
                rpy[2] = MEASURED["thumb_roll_frame_yaw_rad"] * sign
            if short == "thumb_abad":
                rpy[2] += math.radians(MEASURED["thumb_abad_zero_offset_deg"]) * sign
            if short.endswith("_tip"):                             # AgiBot's own mark for the fingertip
                body.add_site(name=f"{side}_{short}", pos=pos + R @ xyz, size=[0.003, 0, 0], group=4, rgba=[1, 0.2, 0.2, 1])
                continue
            b = body.add_body(name=f"{side}_{P}{short}", pos=pos + R @ xyz, quat=quat(R @ rot(rpy)), gravcomp=1)
            set_inertial(b, [inertial(child)])
            if j.get("type") != "fixed":
                lim = j.find("limit")
                b.add_joint(name=f"{side}_{P}{short}_joint", type=HINGE, axis=vec(j.find("axis").get("xyz")), limited=True,
                            range=[float(lim.get("lower")), float(lim.get("upper"))], armature=FINGER["armature"], damping=FINGER["damping"])
            shapes(b, child, np.zeros(3), np.eye(3), 96 if short.endswith("dip") else 48, f"{side}_{short}")
            grow(child.get("name"), b, np.zeros(3), np.eye(3))
    grow(P + "palm", wrist, p0, R0)
    for x in ("thumb_abad", "index_pip", "middle_pip", "ring_pip", "pinky_pip"):
        spec.add_exclude(bodyname1=wrist.name, bodyname2=f"{side}_{P}{x}")
    for outer, c in MEASURED["linkage"][side].items():
        data = np.zeros(mujoco.mjNEQDATA)
        data[:5] = c["poly"]
        spec.add_equality(name=f"{side}_linkage_{outer}", type=mujoco.mjtEq.mjEQ_JOINT, name1=f"{side}_{P}{outer}_joint",
                          name2=f"{side}_{P}{c['driven_by']}_joint", data=data, solref=[0.004, 1.0], solimp=[0.99, 0.999, 0.0005, 0.5, 2.0])


# ------------------------------------------------------------------ everything together
def build(src, waist=False, out=ASSETS):
    spec = mujoco.MjSpec.from_file(str(src / BODY / "x2_ultra.xml"))
    files = {me.name: src / BODY / "meshes" / Path(me.file).name for me in spec.meshes}
    for x in list(spec.actuators) + list(spec.sensors) + list(spec.keys) + list(spec.equalities):
        spec.delete(x)
    # the lower body is frozen: no joints means part of the world
    free = [n for s in SIDES for n in ARM[s]] + (WAIST if waist else [])
    for j in list(spec.joints):
        if j.name not in free:
            spec.delete(j)
    meshes = Meshes(spec, out / "meshes")
    old = list(spec.meshes)
    for b in spec.bodies:
        for g in list(b.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE:           # contact points of the feet: not needed
                spec.delete(g)
            elif g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:       # the head: MuJoCo's JAX version cannot do cylinder against mesh
                g.type, g.size = mujoco.mjtGeom.mjGEOM_CAPSULE, [g.size[0], 0.02, 0]
            elif g.type == MESH and not b.name.endswith("wrist_roll_link"):
                see = not (g.contype or g.conaffinity)
                g.meshname, g.group = meshes.add(g.meshname, files[g.meshname], "see" if see else "touch", 40000 if see else 32), 2 if see else 3
    for s in SIDES:
        add_hand(spec, meshes, s, src)
    for me in old:
        spec.delete(me)
    # the fixed torso would otherwise rub on the shoulder shells (MuJoCo's parent-child filter does not cover fixed bodies)
    for s in SIDES:
        spec.add_exclude(bodyname1="torso_link", bodyname2=f"{s}_shoulder_pitch_link")
    if waist:
        for a, b in (("pelvis", "waist_pitch_link"), ("pelvis", "torso_link"), ("waist_yaw_link", "torso_link")):
            spec.add_exclude(bodyname1=a, bodyname2=b)
    # the motors carry the weight of the arms and hands, as the controller on the robot does
    moving = [b for b in spec.bodies if any(k in b.name for k in ("shoulder", "elbow", "wrist")) or waist and b.name.startswith(("waist", "torso", "head"))]
    for b in moving:
        b.gravcomp = 1

    def motor(joint, tau, kp, kd, armature=None, rng=None):
        j = spec.joint(joint)
        if armature:
            j.armature = armature
        if rng:
            j.range = rng
        if tau != FINGER["torque"]:
            j.actfrclimited, j.actfrcrange = True, [-tau, tau]
        j.actgravcomp = True
        spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[kp] + [0] * 9, biasprm=[0, -kp, -kd] + [0] * 7,
                          inheritrange=1.0, forcelimited=True, forcerange=[-tau, tau])
    for s in SIDES:                                              # the order of robot.JOINTS
        for n, (tau, kp, kd, arm, rng) in zip(ARM[s], ARMS.values()):
            motor(n, tau, kp, kd, arm, rng and (rng if s == "left" or "pitch" in n else (-rng[1], -rng[0])))
        for n in HAND[s]:
            motor(n, FINGER["torque"], FINGER["kp"], FINGER["kd"])
    if waist:
        for n in WAIST:
            motor(n, *WAISTS[n.replace("_joint", "")])
    piano.add_keyboard(spec)
    spec.option.timestep, spec.option.integrator = 0.001, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.modelname, spec.meshdir = "x2_piano_waist" if waist else "x2_piano", str(out / "meshes")
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    for s in SIDES:
        spec.body(f"{s}_wrist_roll_link").add_site(name=f"{s}_wrist", size=[0.006, 0, 0], group=4, rgba=[0.2, 0.6, 1, 1])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.80, 0.86, 0.92], rgb2=[0.45, 0.52, 0.60], width=256, height=1536)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.62, 0.60, 0.56, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[-1, 1, 3], dir=[0.4, -0.3, -1])
    for name, pos, at, fovy in (("front", (1.45, -0.55, 1.45), (0.35, 0, 0.85), 38), ("top", (0.42, 0, 1.75), (0.42, 0, 0.77), 34), ("hands", (0.98, 0, 1.10), (0.36, 0, 0.80), 46)):
        z = np.subtract(pos, at) / np.linalg.norm(np.subtract(pos, at))
        x = np.cross([0, 0, 1.0], z)
        x = np.array([0, -1.0, 0]) if np.linalg.norm(x) < 1e-6 else x / np.linalg.norm(x)
        spec.worldbody.add_camera(name=name, pos=pos, fovy=fovy, quat=quat(np.stack([x, np.cross(z, x), z], 1)))
    m = spec.compile()
    home = np.load(HOME_FILE)["home"]                            # start pose: both hands just above the keys
    q = m.qpos0.copy()
    for n, v in zip(JOINTS, home):
        q[m.joint(n).qposadr[0]] = v
    for i in range(m.neq):
        q[m.jnt_qposadr[m.eq_obj1id[i]]] = np.polyval(m.eq_data[i, :5][::-1], q[m.jnt_qposadr[m.eq_obj2id[i]]])
    spec.add_key(name="home", qpos=q, ctrl=np.r_[home, np.zeros(3 * waist)])
    m = spec.compile()
    text = spec.to_xml().replace(str(out / "meshes"), "meshes")
    f = out / f"{spec.modelname}.xml"
    f.write_text("<!-- Made by x2_piano/setup_model.py from AgiBot's X2 and OmniHand files (Mulan PSL v2), changed. -->\n" + text)
    m = mujoco.MjModel.from_xml_path(str(f))
    print(f"{f.name}: {m.nu} motors, {m.nq - 61} robot joints, 61 keys")
    return m


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--source", help="a clone of AgiBot's repository, instead of downloading")
    src = fetch(a.parse_args().source)
    for waist in (False, True):
        build(src, waist)


if __name__ == "__main__":
    main()
