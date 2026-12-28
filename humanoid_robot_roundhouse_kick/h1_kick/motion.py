"""Roundhouse keyframes and the flat parameter vector the optimizer searches over.

Eight knots: stance, load, chamber, strike, follow-through, retract, land, settle.
Knot 0 is a fixed fighting stance; everything else is optimized starting from the
hand-designed pose below.
"""

import numpy as np

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "torso",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
]
KNOTS = ["stance", "load", "chamber", "strike", "follow", "retract", "land", "settle"]
K, J = len(KNOTS), len(JOINTS)
STANCE_Z = 0.976  # pelvis height with both soles on the floor

_ARMS = {"left_shoulder_pitch": -0.5, "left_shoulder_roll": 0.25, "left_elbow": -0.4,
         "right_shoulder_pitch": -0.5, "right_shoulder_roll": -0.25, "right_elbow": -0.4}
_STANCE = {"left_hip_roll": -0.08, "left_hip_pitch": -0.55, "left_knee": 0.6, "left_ankle": -0.05,
           "right_hip_roll": 0.08, "right_hip_pitch": -0.05, "right_knee": 0.6, "right_ankle": -0.55, **_ARMS}
_SUPPORT = {"left_hip_roll": -0.15, "left_hip_pitch": -0.35, "left_knee": 0.6, "left_ankle": -0.25}
_POSES = [
    _STANCE,
    {**_STANCE, "left_hip_yaw": 0.2, "right_ankle": -0.3, "torso": -0.2},
    {**_ARMS, **_SUPPORT, "left_hip_yaw": 0.0, "right_hip_roll": -0.40, "right_hip_yaw": 0.2,
     "right_hip_pitch": -1.2, "right_knee": 1.7, "torso": -0.3},
    {**_ARMS, **_SUPPORT, "left_hip_yaw": -0.42, "right_hip_roll": -0.35, "right_hip_yaw": 0.42,
     "right_hip_pitch": -1.4, "right_knee": 0.5, "right_ankle": 0.4, "torso": 0.3, "right_shoulder_pitch": 0.6},
    {**_ARMS, **_SUPPORT, "left_hip_yaw": -0.42, "right_hip_roll": -0.1, "right_hip_yaw": 0.42,
     "right_hip_pitch": -1.3, "right_knee": 0.6, "right_ankle": 0.4, "torso": 0.4, "right_shoulder_pitch": 0.6},
    {**_ARMS, **_SUPPORT, "left_hip_yaw": -0.2, "right_hip_roll": -0.2, "right_hip_pitch": -1.0, "right_knee": 1.5},
    _STANCE,
    _STANCE,
]
POSES = np.array([[p.get(j, 0.0) for j in JOINTS] for p in _POSES])
INTERVALS = np.array([0.45, 0.25, 0.18, 0.12, 0.22, 0.35, 0.4])
HOLD = 0.3  # stand still before moving [s]

# Feedback gain shape: [phase, joint, (tilt, tilt rate, CoM offset, CoM velocity)]
G_SHAPE = (4, 6, 4)
G_SCALE = np.array([1.0, 0.2, 1.0, 0.3])
BASE0 = np.array([0.0, 0.0, -0.5])  # start x, y, yaw: bladed, right side back

_N_POSE = (K - 1) * J
DIM = _N_POSE + (K - 1) + int(np.prod(G_SHAPE)) + 3


def decode(z: np.ndarray, limits=None):
    """Map normalized parameters [n, DIM] to (knots, knot times, gains, base pose)."""
    z = np.atleast_2d(z)
    n = len(z)
    a, b = _N_POSE, _N_POSE + K - 1
    knots = np.repeat(POSES[None], n, 0)
    knots[:, 1:] += 0.25 * z[:, :a].reshape(n, K - 1, J)
    if limits is not None:
        knots = np.clip(knots, limits[0], limits[1])
    dt = np.clip(INTERVALS * np.exp(0.25 * z[:, a:b]), 0.06, 0.9)
    times = HOLD + np.c_[np.zeros(n), np.cumsum(dt, 1)]
    gains = z[:, b:-3].reshape(n, *G_SHAPE) * G_SCALE
    xyyaw = BASE0 + z[:, -3:] * np.array([0.08, 0.08, 0.2])
    xyyaw[:, 2] = np.clip(xyyaw[:, 2], -1.1, 0.0)
    base = np.c_[xyyaw[:, :2], np.full(n, STANCE_Z), xyyaw[:, 2]]
    return knots, times, gains, base
