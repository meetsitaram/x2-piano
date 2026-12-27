"""Gymnasium environment: the X2's arms and hands at the piano. Pelvis, legs and head are fixed; the waist too unless waist=True.

    env = X2PianoEnv(notes("jingle_bells"))
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Action: one number in [-1, 1] per motor, in the order of robot.JOINTS, over the motor's range: the angle the motor should go to.
`env.to_action(radians)` converts. 50 actions a second.
"""
import gymnasium
import mujoco
import numpy as np

from . import piano
from .robot import ASSETS, CONTROL_HZ, FINGERS, JOINTS, SIDES, SPEED, WAIST, WAIST_SPEED
from .score import Ear, best_score
from .songs import Note


def load(waist=False):
    f = ASSETS / ("x2_piano_waist.xml" if waist else "x2_piano.xml")
    if not f.exists():
        raise FileNotFoundError("No model yet. Run once:  python -m x2_piano.setup_model")
    return mujoco.MjModel.from_xml_path(str(f))


def random_notes(rng, seconds=10.0, gap=(0.4, 1.0)):
    "practice material: single white keys, each hand near its place"
    out = []
    for hand, keys in (("right", ("c5", "d5", "e5", "f5", "g5")), ("left", ("c3", "d3", "e3", "f3", "g3"))):
        t = 1.0 + rng.uniform(0, 0.5)
        while t < seconds - 1:
            g = rng.uniform(*gap)
            out.append(Note(hand, str(rng.choice(keys)), t, t + 0.6 * g))
            t += g
    return sorted(out, key=lambda n: n.on)


class X2PianoEnv(gymnasium.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, notes=None, waist=False, lookahead=10, limit_speed=True, render_mode=None, camera="front", size=(1280, 720)):
        """notes: a list of Note; None gives new random notes at every reset. lookahead: how many steps of coming notes the observation shows.
        limit_speed: targets move no faster than the real joints can (robot.SPEED)"""
        self.m = load(waist)
        self.d = mujoco.MjData(self.m)
        self.notes, self.random = notes, notes is None
        self.lookahead, self.limit_speed, self.render_mode, self.camera, self.size = lookahead, limit_speed, render_mode, camera, size
        self.names = JOINTS + (WAIST if waist else [])
        self.dt = 1.0 / CONTROL_HZ
        self.substeps = round(self.dt / self.m.opt.timestep)
        self.lo, self.hi = self.m.actuator_ctrlrange.T.copy()
        self.speed = np.r_[SPEED, [WAIST_SPEED] * (3 if waist else 0)]
        self.qa = np.array([self.m.joint(n).qposadr[0] for n in self.names])
        self.va = np.array([self.m.joint(n).dofadr[0] for n in self.names])
        self.ka = np.array([self.m.joint(f"key_{k}").qposadr[0] for k in piano.KEYS])
        self.kv = np.array([self.m.joint(f"key_{k}").dofadr[0] for k in piano.KEYS])
        self.tips = {s: np.array([self.m.site(f"{s}_{f}_tip").id for f in FINGERS]) for s in SIDES}
        self.points = np.array([piano.press_point(k) for k in piano.KEYS])
        self.renderer = None
        n = len(self.names)
        self.action_space = gymnasium.spaces.Box(-1, 1, (n,), np.float32)
        self.observation_space = gymnasium.spaces.Dict({
            "joints": gymnasium.spaces.Box(-np.inf, np.inf, (n,), np.float32), "joint_speeds": gymnasium.spaces.Box(-np.inf, np.inf, (n,), np.float32),
            "targets": gymnasium.spaces.Box(-np.inf, np.inf, (n,), np.float32), "keys": gymnasium.spaces.Box(-1, 2, (61,), np.float32),
            "fingertips": gymnasium.spaces.Box(-np.inf, np.inf, (10, 3), np.float32), "goal": gymnasium.spaces.Box(0, 1, (lookahead + 1, 2, 61), np.float32)})

    def to_action(self, radians):
        return (2 * (np.asarray(radians) - self.lo) / (self.hi - self.lo) - 1).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.random:
            self.notes = random_notes(self.np_random)
        self.steps = int(np.ceil((max(n.off for n in self.notes) + 1.0) / self.dt))
        self.goal = np.zeros((self.steps + self.lookahead + 2, 2, 61), np.float32)            # time, hand (right, left), key
        for n in self.notes:
            self.goal[round(n.on / self.dt):max(round(n.off / self.dt), round(n.on / self.dt) + 1), SIDES.index(n.hand), piano.INDEX[n.key]] = 1
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        mujoco.mj_forward(self.m, self.d)
        self.target, self.k, self.ear = self.d.ctrl.copy(), 0, Ear(self.m.opt.timestep)
        return self._obs(), {}

    def step(self, action):
        want = self.lo + (np.clip(np.asarray(action, float), -1, 1) + 1) / 2 * (self.hi - self.lo)
        before = self.target
        step = self.speed * self.dt
        self.target = before + np.clip(want - before, -step, step) if self.limit_speed else want
        self.d.ctrl[:] = self.target
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
            self.ear(piano.depth(self.d.qpos[self.ka]), piano.depth(self.d.qvel[self.kv]))
        self.k += 1
        parts = self.reward_parts(before)
        done = self.k >= self.steps
        bad = not np.isfinite(self.d.qpos).all()
        info = dict(reward_parts=parts)
        if done:
            info["score"] = best_score(self.notes, self.ear.heard)
        return self._obs(), 0.0 if bad else float(sum(parts.values())), bad, done, info

    def reward_parts(self, before):
        "a simple start; replace it with your own"
        goal = self.goal[self.k]
        want, down = goal.max(0) > 0, self.ear.down
        near = []
        for h, s in enumerate(SIDES):                       # the closest fingertip to each wanted key of that hand
            for i in np.flatnonzero(goal[h]):
                near.append(np.exp(-np.linalg.norm(self.d.site_xpos[self.tips[s]] - self.points[i], axis=1).min() / 0.02))
        return dict(press=0.5 * float(down[want].mean()) if want.any() else 0.5, clean=0.5 * float(not (down & ~want).any()),
                    reach=0.2 * float(np.mean(near)) if near else 0.2, calm=-0.01 * float(np.square((self.target - before) / (self.speed * self.dt)).mean()))

    def _obs(self):
        d = self.d
        f = lambda x: np.asarray(x, np.float32)
        return dict(joints=f(d.qpos[self.qa]), joint_speeds=f(d.qvel[self.va]), targets=f(self.target), keys=f(piano.depth(d.qpos[self.ka]) / piano.TRAVEL).clip(-1, 2),
                    fingertips=f(np.concatenate([d.site_xpos[self.tips[s]] for s in SIDES])), goal=self.goal[self.k:self.k + self.lookahead + 1].copy())

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, self.size[1], self.size[0])
        self.renderer.update_scene(self.d, self.camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
