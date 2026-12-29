"""Batched whole-body kinematics and inverse kinematics in NumPy.

Poses are 29 numbers: pelvis x, y, z, yaw, pitch, roll, then the 23 joints in simulation order.
Every function works on a batch of F poses at once, so whole motions are solved together.
"""

from functools import lru_cache

import numpy as np

import newton
from g1_combo import robot

ROOT = 6


def _quat_matrix(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*x.shape, 3, 3)


def _axis_matrix(axis, angle):
    """Rotation about one fixed axis by a batch of angles."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


class Body:
    """Kinematic tree of the G1, read from the same builder the simulation uses."""

    def __init__(self):
        b = newton.ModelBuilder()
        self.names = robot.add_robot(b, visuals=False)
        self.links = [robot.short(l) for l in b.body_label]
        self.link = {n: i for i, n in enumerate(self.links)}
        self.dof = {n.removesuffix("_joint"): ROOT + i for i, n in enumerate(self.names)}
        self.mass = np.array(b.body_mass)
        self.com = np.array([list(c) for c in b.body_com])
        self.inertia = np.array([np.array(i).reshape(3, 3) for i in b.body_inertia])
        self.armature = np.array(b.joint_armature[6:29])
        self.lower = np.r_[np.full(ROOT, -np.inf), b.joint_limit_lower[6:29]]
        self.upper = np.r_[np.full(ROOT, np.inf), b.joint_limit_upper[6:29]]
        self.effort = np.array(b.joint_effort_limit[6:29])
        self.speed = np.array(b.joint_velocity_limit[6:29])
        self.tree = []  # (dof, parent link, child link, X_parent, X_child inverse, axis), parents first
        nb = len(self.links)
        self.affects = np.zeros((29, nb), bool)  # does dof j move link i?
        self.affects[:ROOT] = True
        for j, kind in enumerate(b.joint_type):
            if kind != newton.JointType.REVOLUTE:
                continue
            xp, xc = np.array(list(b.joint_X_p[j])), np.array(list(b.joint_X_c[j]))
            rc = _quat_matrix(xc[3:]).T
            d, child = b.joint_qd_start[j], b.joint_child[j]
            axis = np.array(list(b.joint_axis[d]))
            self.tree.append((d, b.joint_parent[j], child, _quat_matrix(xp[3:]), xp[:3], rc, -rc @ xc[:3], axis))
        for d, _, child, *_ in self.tree:
            moved = {child}
            for _, p, c, *_ in self.tree:
                if p in moved:
                    moved.add(c)
            self.affects[d, list(moved)] = True

    def fk(self, q):
        """Returns link rotations [F, L, 3, 3], positions [F, L, 3], and each dof's axis and origin [F, 29, 3]."""
        q = np.atleast_2d(q)
        n = len(q)
        rot, pos = np.zeros((n, len(self.links), 3, 3)), np.zeros((n, len(self.links), 3))
        axis, origin = np.zeros((n, 29, 3)), np.zeros((n, 29, 3))
        yaw = _axis_matrix((0, 0, 1), q[:, 3])
        pitch = yaw @ _axis_matrix((0, 1, 0), q[:, 4])
        rot[:, 0], pos[:, 0] = pitch @ _axis_matrix((1, 0, 0), q[:, 5]), q[:, :3]
        axis[:, 3], axis[:, 4], axis[:, 5] = (0, 0, 1), yaw[:, :, 1], pitch[:, :, 0]
        origin[:, 3:6] = q[:, None, :3]
        for d, p, c, rp, tp, rc, tc, a in self.tree:
            frame = rot[:, p] @ rp
            origin[:, d], axis[:, d] = pos[:, p] + rot[:, p] @ tp, frame @ a
            r = frame @ _axis_matrix(a, q[:, d])
            rot[:, c], pos[:, c] = r @ rc, origin[:, d] + r @ tc
        return rot, pos, axis, origin

    def centre_of_mass(self, rot, pos):
        c = pos + np.einsum("flij,lj->fli", rot, self.com)
        return np.einsum("l,flj->fj", self.mass, c) / self.mass.sum(), c

    def to_sim(self, q):
        """29-number poses -> the simulator's 30 (pelvis position, quaternion xyzw, joints)."""
        q = np.atleast_2d(q)
        (sy, sp, sr), (cy, cp, cr) = np.sin(q[:, 3:6].T / 2), np.cos(q[:, 3:6].T / 2)
        quat = np.stack([cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr,
                         sy * cp * cr - cy * sp * sr, cy * cp * cr + sy * sp * sr], 1)
        return np.c_[q[:, :3], quat, q[:, ROOT:]]


@lru_cache
def body() -> Body:
    return Body()


class Goals:
    """Weighted targets for a batch of F poses. Weights may differ per pose; zero switches a target off."""

    def __init__(self, reference, posture_weight):
        self.reference = np.atleast_2d(np.asarray(reference, float))
        self.n = len(self.reference)
        self.posture = np.broadcast_to(posture_weight, self.reference.shape)
        self.items = []

    def _add(self, kind, link, local, target, weight):
        self.items.append((kind, link, np.asarray(local, float), np.broadcast_to(target, (self.n, 3)),
                           np.broadcast_to(weight, (self.n,))))

    def point(self, link, local, target, weight):
        """Bring a point fixed on `link` to a world position."""
        self._add("point", link, local, target, weight)

    def direction(self, link, local, target, weight):
        """Align a direction fixed on `link` with a world direction."""
        self._add("direction", link, local, target, weight)

    def com_xy(self, target, weight):
        """Bring the centre of mass over a floor position (z is ignored)."""
        self._add("com", None, (0, 0, 0), np.c_[np.broadcast_to(target, (self.n, 2)), np.zeros(self.n)], weight)


def solve(goals: Goals, iterations: int = 60) -> np.ndarray:
    """Damped least squares with joint limits."""
    k = body()
    q = goals.reference.copy()
    margin = 0.02
    lo, hi = k.lower + margin, k.upper - margin
    lo[[k.dof["left_knee"], k.dof["right_knee"]]] = np.radians(5.0)  # the USD lets knees bend backwards by 19 deg
    q = np.clip(q, lo, hi)
    for _ in range(iterations):
        rot, pos, axis, origin = k.fk(q)
        a = np.einsum("fi,ij->fij", goals.posture, np.eye(29))  # normal matrix
        g = goals.posture * (goals.reference - q)
        for kind, link, local, target, w in goals.items:
            if kind == "com":
                c, each = k.centre_of_mass(rot, pos)
                arm = each[:, None] - origin[:, :, None]
                jac = np.einsum("jl,l,fjlc->fjc", k.affects, k.mass / k.mass.sum(),
                                np.cross(axis[:, :, None], arm))
                jac[:, :3] = np.eye(3)
                jac[:, :, 2] = 0.0
                err = target - c
                err[:, 2] = 0.0
            else:
                i = k.link[link]
                v = rot[:, i] @ local
                arm = v[:, None] if kind == "direction" else (pos[:, i] + v)[:, None] - origin
                jac = np.cross(axis, arm) * k.affects[:, i][None, :, None]
                jac[:, :3] = 0.0 if kind == "direction" else np.eye(3)
                err = target - (v if kind == "direction" else pos[:, i] + v)
            a += np.einsum("f,fic,fjc->fij", w, jac, jac)
            g += np.einsum("f,fic,fc->fi", w, jac, err)
        stuck = ((q <= lo + 1e-9) & (g < 0)) | ((q >= hi - 1e-9) & (g > 0))  # joints pressed against a stop
        g = np.where(stuck, 0.0, g)
        a = np.where(stuck[:, :, None] | stuck[:, None, :], 0.0, a) + np.eye(29) * (1e-6 + stuck[:, :, None] * 1.0)
        step = np.clip(np.linalg.solve(a, g[..., None])[..., 0], -0.25, 0.25)
        q = np.clip(q + step, lo, hi)
        if np.abs(step).max() < 1e-6:
            break
    return q
