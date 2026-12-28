"""For hand policies that start at the wrist: turns wanted wrist poses into arm angles, so such a policy can drive the whole upper body.

    arms = WristToArm(env.m)
    pos, quat = arms.pose("right", joint_targets)                       # wrist pose (site 'right_wrist') for a row of 34 joint angles
    joint_targets = arms.solve(joint_targets, right=(pos, quat), left=None)       # joint_targets with new arm angles; the hands stay as given

A wrist pose is the pose of the last arm link (wrist roll), which carries the palm. The arm has 7 joints for 6 numbers; the spare one is kept
close to where it was.
"""
import mujoco
import numpy as np

from .robot import COLUMNS, JOINTS


class WristToArm:
    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("home").id)
        self.qa = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self.va = np.array([m.joint(n).dofadr[0] for n in JOINTS])
        self.range = np.array([m.joint(n).range for n in JOINTS])

    def _put(self, joint_targets):
        self.d.qpos[self.qa] = joint_targets
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def pose(self, side, joint_targets):
        self._put(joint_targets)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.d.site(f"{side}_wrist").xmat)
        return self.d.site(f"{side}_wrist").xpos.copy(), q

    def solve(self, joint_targets, right=None, left=None, steps=60, tol=(1e-4, 1e-3)):
        """tol: metres, radians. Stops at the joint limits: look at self.error (metres, radians per side) if a pose may be out of reach"""
        q, self.error = np.array(joint_targets, float), {}
        for side, goal in (("right", right), ("left", left)):
            if goal is None:
                continue
            c = np.arange(34)[COLUMNS[f"{side}_arm"]]
            start, sid = q[c].copy(), self.m.site(f"{side}_wrist").id
            jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            for i in range(steps + 1):
                self._put(q)
                now, back, turn, r = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
                mujoco.mju_mat2Quat(now, self.d.site_xmat[sid])
                mujoco.mju_negQuat(back, now)
                mujoco.mju_mulQuat(turn, np.asarray(goal[1], float), back)
                mujoco.mju_quat2Vel(r, turn, 1.0)
                e = np.r_[goal[0] - self.d.site_xpos[sid], r]
                self.error[side] = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
                if i == steps or (self.error[side][0] < tol[0] and self.error[side][1] < tol[1]):
                    break
                mujoco.mj_jacSite(self.m, self.d, jp, jr, sid)
                w = np.r_[np.ones(3), np.full(3, 0.15)]
                J, free = np.vstack([jp, jr])[:, self.va[c]] * w[:, None], np.ones(7, bool)
                for _ in range(7):                            # joints that would leave their range stay at the end of it
                    A = J * free
                    P = A.T @ np.linalg.inv(A @ A.T + 1e-6 * np.eye(6))
                    dq = P @ (e * w) + (np.diag(free * 1.0) - P @ A) @ (0.2 * (start - q[c]))
                    dq *= min(1, 0.3 / max(np.abs(dq).max(), 1e-9))
                    out = free & ((q[c] + dq < self.range[c, 0] - 1e-9) & (q[c] < self.range[c, 0] + 1e-6) | (q[c] + dq > self.range[c, 1] + 1e-9) & (q[c] > self.range[c, 1] - 1e-6))
                    if not out.any():
                        break
                    free &= ~out
                q[c] = np.clip(q[c] + dq, self.range[c, 0], self.range[c, 1])
        return q
