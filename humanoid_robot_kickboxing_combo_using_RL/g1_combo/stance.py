"""Orthodox guard: left side leads, feet flat and staggered, fists up.

`solve_legs` is a small inverse-kinematics solver that places both feet; Phase 2 reuses it for keyframes.
"""

from functools import lru_cache

import numpy as np
import warp as wp

import newton
from g1_combo import robot

ANKLE_HEIGHT = 0.0344  # ankle joint above the sole [m]
LEGS = [f"{s}_{j}_joint" for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
PELVIS_YAW = np.radians(-35.0)  # bladed: left shoulder toward the bag
PELVIS_XY = (-0.02, 0.02)  # centre of the region that holds passively
PELVIS_Z = 0.70
# Ankle x, y and foot heading, in the frame where the bag is along +X.
LEFT_FOOT = (0.15, 0.07, np.radians(-15.0))
RIGHT_FOOT = (-0.15, -0.10, np.radians(-50.0))
# Zero elbow pitch is already a 90 degree bend; positive straightens the arm.
ARMS = {
    "torso_joint": 0.15,
    "left_shoulder_pitch_joint": -0.75, "left_shoulder_roll_joint": 0.15, "left_shoulder_yaw_joint": 0.0,
    "left_elbow_pitch_joint": -0.15, "left_elbow_roll_joint": 0.0,
    "right_shoulder_pitch_joint": -0.65, "right_shoulder_roll_joint": -0.15, "right_shoulder_yaw_joint": 0.0,
    "right_elbow_pitch_joint": -0.20, "right_elbow_roll_joint": 0.0,
}


class Kinematics:
    """Forward kinematics of a single G1 on the CPU."""

    def __init__(self):
        b = newton.ModelBuilder()
        self.names = robot.add_robot(b, visuals=False)
        self.body = {robot.short(l): i for i, l in enumerate(b.body_label)}
        self.model = b.finalize(device="cpu")
        self.state = self.model.state()
        self.lower = self.model.joint_limit_lower.numpy()[6:]
        self.upper = self.model.joint_limit_upper.numpy()[6:]

    def fk(self, q: np.ndarray) -> np.ndarray:
        """q = pelvis position (3), quaternion xyzw (4), joints (23). Returns [bodies, 7]."""
        jq = wp.array(q.astype(np.float32), dtype=float, device="cpu")
        newton.eval_fk(self.model, jq, self.model.joint_qd, self.state)
        return self.state.body_q.numpy()


@lru_cache
def kinematics() -> Kinematics:
    return Kinematics()


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


def rotate(q: np.ndarray, v) -> np.ndarray:
    u, w = q[:3], q[3]
    t = 2.0 * np.cross(u, v)
    return np.asarray(v) + w * t + np.cross(u, t)


def solve_legs(q: np.ndarray, left, right) -> np.ndarray:
    """Adjust the 12 leg joints so both soles lie flat on the floor at (x, y, heading)."""
    kin = kinematics()
    idx = [7 + kin.names.index(n) for n in LEGS]
    q = q.copy()

    def error(q):
        x, e = kin.fk(q), []
        for side, (fx, fy, yaw) in (("left", left), ("right", right)):
            foot = x[kin.body[f"{side}_ankle_roll_link"]]
            up, fwd = rotate(foot[3:], [0.0, 0.0, 1.0]), rotate(foot[3:], [1.0, 0.0, 0.0])
            e += [*(foot[:3] - (fx, fy, ANKLE_HEIGHT)), up[0], up[1], fwd[1] * np.cos(yaw) - fwd[0] * np.sin(yaw)]
        return np.array(e)

    lo, hi = kin.lower[np.array(idx) - 7], kin.upper[np.array(idx) - 7]
    for _ in range(40):
        e = error(q)
        if np.abs(e).max() < 2.0e-4:
            return q
        jac = np.zeros((12, 12))
        for k, i in enumerate(idx):
            p = q.copy()
            p[i] += 1.0e-3
            jac[:, k] = (error(p) - e) / 1.0e-3
        step = np.linalg.solve(jac.T @ jac + 1.0e-5 * np.eye(12), jac.T @ e)
        q[idx] = np.clip(q[idx] - np.clip(step, -0.3, 0.3), lo, hi)
    raise RuntimeError(f"feet not reachable, residual {np.abs(e).max():.4f}")


@lru_cache
def _guard() -> tuple:
    kin = kinematics()
    q = np.zeros(30)
    q[:3] = *PELVIS_XY, PELVIS_Z
    q[3:7] = yaw_quat(PELVIS_YAW)
    for name, v in ARMS.items():
        q[7 + kin.names.index(name)] = v
    for s in ("left", "right"):  # start from bent knees so the solver bends them the right way
        for j, v in (("hip_pitch", -0.3), ("knee", 0.6), ("ankle_pitch", -0.3)):
            q[7 + kin.names.index(f"{s}_{j}_joint")] = v
    return tuple(solve_legs(q, LEFT_FOOT, RIGHT_FOOT))


def guard() -> np.ndarray:
    """Pelvis pose (7) and joint angles (23) of the guard."""
    return np.array(_guard())
