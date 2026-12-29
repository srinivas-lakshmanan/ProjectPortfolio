"""The trained kickboxing controller, independent of any physics engine. Needs only NumPy.

    c = KickboxingController("combo_head")
    every 0.02 s:
        joint_targets = c.step(state)      # 23 position targets [rad] for the joint motors, held until the next call

`state` is a dict of world-frame SI values; joints are in the order of `c.joint_names`:
    pelvis_position          (3)
    pelvis_quat_xyzw         (4)
    pelvis_com_velocity      (3)  velocity of the pelvis link's centre of mass, not of its origin
    pelvis_angular_velocity  (3)
    joint_position           (23)
    joint_velocity           (23)
    bag_com_position         (3)
    bag_com_velocity         (3)
    bag_contact              bool: did any part of the robot touch the bag since the previous call?
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rotate(q, v):
    """Rotate v by the quaternion q (xyzw)."""
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def unrotate(q, v):
    return rotate(np.array([-q[0], -q[1], -q[2], q[3]]), v)


def multiply(a, b):
    return np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]), a[3] * b[3] - a[:3] @ b[:3]]


class KickboxingController:
    def __init__(self, task: str = "combo_head", network=None):
        """`network` maps an observation (168) to an action (23). By default the weights are evaluated in NumPy;
        pass your own function to use policy.onnx instead."""
        self.spec = json.loads((HERE / "spec.json").read_text())
        if task not in self.spec["tasks"]:
            raise ValueError(f"unknown task {task!r}, choose from {self.spec['tasks']}")
        self.joint_names = [j["name"] for j in self.spec["joints"]]
        self.guard = np.array([j["guard_rad"] for j in self.spec["joints"]])
        self.ref = dict(np.load(HERE / "policy" / "references" / f"{task}.npz"))
        self.last = len(self.ref["q"]) - 1  # the final frame; the guard is held from here on
        self.weights = dict(np.load(HERE / "policy" / "policy_weights.npz"))
        self.network = network or self._numpy_network
        self.reset()

    def reset(self):
        self.frame, self.action, self.touched = 0, np.zeros(len(self.joint_names)), False

    @property
    def finished(self) -> bool:
        return self.frame >= self.last

    @property
    def stage(self) -> int:
        """Which strike of the combo is being thrown now, from 0."""
        return int(self.ref["stage"][min(self.frame, self.last)])

    def _numpy_network(self, obs):
        w = self.weights
        x = (obs - w["obs_mean"]) * w["obs_scale"]
        n = sum(k.startswith("weight_") for k in w)
        for i in range(n):
            x = w[f"weight_{i}"] @ x + w[f"bias_{i}"]
            if i < n - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))  # ELU
        return x

    def observe(self, s: dict) -> np.ndarray:
        r, f = self.ref, min(self.frame, self.last)
        now, soon = min(f + 1, self.last), min(f + 6, self.last)
        root, pelvis = np.asarray(s["pelvis_quat_xyzw"], float), np.asarray(s["pelvis_position"], float)
        heading = 2.0 * np.arctan2(root[2], root[3])
        flat = np.array([0.0, 0.0, np.sin(heading / 2), np.cos(heading / 2)])  # yaw only
        turn = multiply(np.r_[-root[:3], root[3]], r["q"][now, 3:7])
        turn = turn * np.sign(turn[3] + 1e-9)
        obs = np.concatenate([
            unrotate(root, np.array([0.0, 0.0, -1.0])),                       # 0    gravity direction in the pelvis
            unrotate(root, s["pelvis_com_velocity"]),                         # 3
            unrotate(root, s["pelvis_angular_velocity"]) * 0.25,              # 6
            s["joint_position"] - self.guard,                                 # 9
            np.asarray(s["joint_velocity"]) * 0.05,                           # 32
            self.action,                                                      # 55   previous action
            r["q"][now, 7:] - self.guard,                                     # 78   reference pose one step ahead
            r["q"][soon, 7:] - self.guard,                                    # 101  ... and six steps ahead
            r["joint_velocity"][now] * 0.05,                                  # 124
            unrotate(flat, r["q"][now, :3] - pelvis),                         # 147  how far off the reference we are
            turn[:3],                                                         # 150
            pelvis[2:3],                                                      # 153
            unrotate(flat, s["bag_com_position"] - pelvis),                   # 154
            unrotate(flat, s["bag_com_velocity"]),                            # 157
            np.eye(len(self.spec["skills"]))[r["skill"][f]],                  # 160  which strike
            [r["progress"][f]],                                               # 166
            [float(self.touched)],                                            # 167  bag hit yet during this strike?
        ])
        limit = self.spec["control"]["observation_clip"]
        return np.clip(np.nan_to_num(obs), -limit, limit)

    def step(self, state: dict) -> np.ndarray:
        c = self.spec["control"]
        if self.frame > 0:
            before = self.ref["stage"][min(self.frame - 1, self.last)]
            # A contact made during the previous strike does not count for a new one.
            self.touched = (self.touched or bool(state["bag_contact"])) and before == self.stage
        self.observation = self.observe(state)
        self.action = np.clip(self.network(self.observation), -c["action_clip"], c["action_clip"])
        self.frame += 1
        return self.ref["q"][min(self.frame, self.last), 7:] + c["action_scale_rad"] * self.action
