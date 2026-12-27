import mujoco
import numpy as np
import pytest

from x2_piano import piano
from x2_piano.env import X2PianoEnv, load
from x2_piano.real_hand import to_robot
from x2_piano.robot import HOME_FILE, JOINTS, SIDES, WAIST
from x2_piano.score import Heard, score
from x2_piano.songs import Note, notes
from x2_piano.wrist import WristToArm

MOTION = np.load(HOME_FILE)["target"]


@pytest.mark.parametrize("waist", [False, True])
def test_only_the_upper_body_moves(waist):
    m = load(waist)
    names = [m.joint(j).name for j in range(m.njnt)]
    assert not [n for n in names if any(k in n for k in ("hip", "knee", "ankle", "floating", "head"))]
    assert [m.actuator(i).name for i in range(m.nu)] == JOINTS + (WAIST if waist else [])
    assert sum(n.startswith("key_") for n in names) == 61


def test_keyboard_layout():
    assert piano.KEYS[0] == "c2" and piano.KEYS[-1] == "c7" and piano.MIDI["c4"] == 60 and piano.MIDI["a4"] == 69
    assert (np.diff(piano.KEY_Y) < 0).all()                                                    # high notes to the robot's right
    m = load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for k in piano.KEYS:                                                                      # pushing a key moves its front down
        b, q = m.body(f"key_{k}").id, m.joint(f"key_{k}").qposadr[0]
        z = d.geom(f"key_{k}").xpos[2]
        d.qpos[q] = m.joint(f"key_{k}").range[1]
        mujoco.mj_kinematics(m, d)
        assert d.geom(f"key_{k}").xpos[2] < z - 0.002


def test_keys_do_not_touch_and_stay_up():
    m = load()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for _ in range(1000):
        mujoco.mj_step(m, d)
    q = [d.joint(f"key_{k}").qpos[0] for k in piano.KEYS]
    assert np.abs(piano.depth(q)).max() < 2e-4
    err = [np.degrees(abs(d.joint(n).qpos[0] - d.ctrl[i])) for i, n in enumerate(JOINTS)]
    assert max(err) < 1.0, dict(zip(JOINTS, np.round(err, 2)))                                # holds its pose, weight and all


def test_score():
    N = [Note("right", "c5", 1.0, 1.5), Note("right", "d5", 2.0, 2.5)]
    s = score(N, [Heard("c5", 1.05, 1.4, 0.2), Heard("e5", 2.0, 2.1, 0.05)])
    assert (s["hit"], s["wrong"], s["loud_enough"]) == (1, 1, 1)
    assert score(N, [])["hit"] == 0


def test_jingle_bells():
    env = X2PianoEnv(notes("jingle_bells"))
    env.reset(seed=0)
    for k in range(env.steps):
        _, _, bad, done, info = env.step(env.to_action(MOTION[min(k, len(MOTION) - 1)]))
        assert not bad
    s = info["score"]
    assert done and s["hit"] >= 111 and s["wrong"] <= 3, s


def test_env_is_a_gymnasium_env_and_repeatable():
    from gymnasium.utils.env_checker import check_env
    check_env(X2PianoEnv(), skip_render_check=True)


def test_wrist_poses():
    ik, rng = WristToArm(load()), np.random.default_rng(0)
    for _ in range(20):
        a, b = MOTION[rng.integers(len(MOTION), size=2)]
        q = ik.solve(a, right=ik.pose("right", b), left=ik.pose("left", b))
        assert max(ik.error[s][0] for s in SIDES) < 1e-3 and max(ik.error[s][1] for s in SIDES) < 1e-2, ik.error
        assert np.allclose(q[7:17], a[7:17]) and np.allclose(q[24:], a[24:])


def test_real_hand_angles():
    out = to_robot(MOTION[:, 7:17], "right")
    assert out.shape == (len(MOTION), 10) and np.isfinite(out).all() and out[:, 4].min() >= 0 and out[:, 4].max() <= 90
