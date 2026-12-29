"""Hand-made reference motions: jab, cross, switch kick, rear kick (head and leg), and the full combo.

Each motion is a short list of key poses. A key pose names what matters (where the feet are, where the strike
lands, which foot carries the weight) plus a rough posture; inverse kinematics fills in the joints. Poses are
joined by a smooth curve and the planted feet are then re-solved on every frame so they do not slide.

    python -m g1_combo.motions      # rebuild references/*.npz
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from g1_combo import ik, stance
from g1_combo.bag import BagConfig, bag_meshes

OUT = Path(__file__).resolve().parents[1] / "references"
RATE = 200  # frames per second; the 50 Hz policy reads every fourth
BAG = BagConfig()
BAG_RADIUS = bag_meshes(BAG.scale)[1]["radius"]

BALL = (0.10, 0.0, -0.0344)  # ball of the foot in the ankle frame
TOE = 0.0375  # ball to the front edge of the sole
SOLE_CENTRE = 0.036 - 0.10  # sole centre relative to the ball, along the foot


@dataclass(frozen=True)
class Foot:
    """A planted foot: ball position, heading and heel lift [deg]."""

    x: float
    y: float
    yaw: float
    heel: float = 0.0


@dataclass(frozen=True)
class Strike:
    """Where a limb meets the bag. `angle` is measured round the bag from the side facing the robot
    (positive toward the robot's right), `depth` is how far past the surface to aim [m]."""

    link: str
    local: tuple  # striking point in the link frame
    front: tuple  # link direction that should face into the bag
    radius: float  # collider radius at that point
    height: float
    angle: float
    depth: float = 0.0
    front_weight: float = 0.02


@dataclass(frozen=True)
class Key:
    t: float
    pose: dict = field(default_factory=dict)  # changes to the guard, [m] and [deg]
    left: Foot | None = None  # None = in the air
    right: Foot | None = None
    strike: Strike | None = None
    weight_on: float = 0.5  # share of the weight on the left foot (1 = left only)


@lru_cache
def _guard() -> tuple:
    q = stance.guard()
    return (*q[:3], stance.PELVIS_YAW, 0.0, 0.0, *q[7:])


def guard_pose() -> np.ndarray:
    return np.array(_guard())


def _foot(ankle) -> Foot:
    x, y, yaw = ankle
    return Foot(x + BALL[0] * np.cos(yaw), y + BALL[0] * np.sin(yaw), np.degrees(yaw))


LEFT, RIGHT = _foot(stance.LEFT_FOOT), _foot(stance.RIGHT_FOOT)
START = Key(0.0, {}, LEFT, RIGHT)

ROOT_NAMES = {"x": 0, "y": 1, "z": 2, "yaw": 3, "pitch": 4, "roll": 5}


def _posture(changes: dict) -> np.ndarray:
    q, k = guard_pose(), ik.body()
    for name, v in changes.items():
        if name in ("x", "y", "z"):
            q[ROOT_NAMES[name]] = v
        else:
            q[ROOT_NAMES[name] if name in ROOT_NAMES else k.dof[name]] = np.radians(v)
    return q


def _add_foot(g: ik.Goals, side: str, feet: list, on, sharp: float):
    """Pin the given feet. `feet` holds one Foot per pose, `on` says which are planted."""
    link = f"{side}_ankle_roll_link"
    yaw, heel = np.radians([f.yaw for f in feet]), np.radians([f.heel for f in feet])
    # The sole is rigid, so a lifted heel tips the foot onto its toes: raise the ball to keep them on the floor.
    x = np.array([[f.x, f.y, TOE * np.sin(h)] for f, h in zip(feet, heel)])
    fwd = np.stack([np.cos(yaw) * np.cos(heel), np.sin(yaw) * np.cos(heel), -np.sin(heel)], 1)
    left = np.stack([-np.sin(yaw), np.cos(yaw), 0 * yaw], 1)
    w = sharp * np.asarray(on, float)
    g.point(link, BALL, x, 100 * w)
    g.direction(link, (1, 0, 0), fwd, w)
    g.direction(link, (0, 1, 0), left, w)


def strike_target(s: Strike):
    """World position for the striking point, and the direction into the bag."""
    a = np.radians(s.angle)
    into = np.array([np.cos(a), np.sin(a), 0.0])
    centre = np.array([BAG.x, BAG.y, s.height])
    return centre - into * (BAG_RADIUS + s.radius - s.depth), into


def _solve_keys(keys: list) -> np.ndarray:
    """Every key pose at once."""
    n, k = len(keys), ik.body()
    ref = np.array([_posture(key.pose) for key in keys])
    posture = np.full((n, 29), 3e-3)
    posture[:, 0:2] = 1e-2
    posture[:, 2] = 0.3
    for i, key in enumerate(keys):
        for side in ("left", "right"):
            if getattr(key, side) is not None:  # planted legs follow the feet, not the posture guess
                posture[i, [k.dof[f"{side}_{j}"] for j in
                            ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]] = 1e-5
    # Guard keys reproduce the Phase 1 stance exactly; it was tuned to stand by itself.
    in_guard = [not key.pose and key.left == LEFT and key.right == RIGHT for key in keys]
    posture[in_guard] = 100.0
    g = ik.Goals(ref, posture)
    for side in ("left", "right"):
        feet = [getattr(key, side) for key in keys]
        _add_foot(g, side, [f or LEFT for f in feet], [f is not None for f in feet], 1.0)
    for i, key in enumerate(keys):
        on = np.arange(n) == i
        if key.strike:
            s = key.strike
            target, into = strike_target(s)
            g.point(s.link, s.local, target, 30.0 * on)
            g.direction(s.link, s.front, into, s.front_weight * on)
        if (key.left or key.right) and not in_guard[i]:
            def sole(f):
                return np.array([f.x + SOLE_CENTRE * np.cos(np.radians(f.yaw)), f.y + SOLE_CENTRE * np.sin(np.radians(f.yaw))])
            l, r = key.left and sole(key.left), key.right and sole(key.right)
            over = l if key.right is None else r if key.left is None else key.weight_on * l + (1 - key.weight_on) * r
            g.com_xy(over, 10.0 * on)
    return ik.solve(g, 150)


def _curve(t, y, x):
    """Monotone cubic through (t, y): no overshoot between key poses."""
    h, d = np.diff(t)[:, None], np.diff(y, axis=0) / np.diff(t)[:, None]
    m = np.zeros_like(y)
    a, b = d[:-1], d[1:]
    same = a * b > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    m[1:-1] = np.where(same, (w1 + w2) / (w1 / np.where(same, a, 1) + w2 / np.where(same, b, 1)), 0.0)
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    s, hi = ((x - t[i]) / (t[i + 1] - t[i]))[:, None], h[i]
    return ((2 * s**3 - 3 * s**2 + 1) * y[i] + (s**3 - 2 * s**2 + s) * hi * m[i]
            + (3 * s**2 - 2 * s**3) * y[i + 1] + (s**3 - s**2) * hi * m[i + 1])


@dataclass
class Motion:
    name: str
    part: str  # striking limb
    t: np.ndarray
    q: np.ndarray  # [frames, 29], see ik.py
    planted: np.ndarray  # [frames, 2] left, right
    keys: np.ndarray  # key pose times
    strike: Strike


def build(name: str, part: str, keys: list) -> Motion:
    times = np.array([k.t for k in keys])
    poses = _solve_keys(keys)
    t = np.arange(round(times[-1] * RATE) + 1) / RATE
    q = _curve(times, poses, t)
    seg = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(keys) - 2)
    planted = np.zeros((len(t), 2), bool)
    g = ik.Goals(q, np.r_[np.full(3, 0.3), np.full(3, 0.1), np.full(23, 3e-3)])
    for c, side in enumerate(("left", "right")):
        feet = [getattr(k, side) for k in keys]
        # Planted between two keys only if the ball of the foot is in the same place in both.
        hold = np.array([bool(a and b and np.hypot(a.x - b.x, a.y - b.y) < 1e-6) for a, b in zip(feet, feet[1:])])
        planted[:, c] = hold[seg]
        frames = [Foot(feet[s].x, feet[s].y, *_between(feet[s], feet[s + 1], times[s], times[s + 1], x))
                  if hold[s] else LEFT for s, x in zip(seg, t)]
        _add_foot(g, side, frames, planted[:, c], 10.0)
    # In flight the centre of mass must follow a parabola: shift the pelvis to make it so.
    air = ~planted.any(1)
    q = ik.solve(g, 200)
    strike = next(k.strike for k in keys if k.strike)
    if air.any():
        q = _ballistic(q, t, air)
    return Motion(name, part, t, q, planted, times, strike)


def _between(a: Foot, b: Foot, t0, t1, t):
    s = np.clip((t - t0) / (t1 - t0), 0, 1)
    s = s * s * (3 - 2 * s)
    return a.yaw + (b.yaw - a.yaw) * s, a.heel + (b.heel - a.heel) * s


def _ballistic(q, t, air):
    k = ik.body()
    edges = np.flatnonzero(np.diff(np.r_[0, air.astype(int), 0]))
    for a, b in edges.reshape(-1, 2):
        i0, i1 = max(a - 1, 0), min(b, len(t) - 1)
        rot, pos, *_ = k.fk(q[i0:i1 + 1])
        c = k.centre_of_mass(rot, pos)[0]
        x = t[i0:i1 + 1] - t[i0]
        path = c[0] + (c[-1] - c[0]) * (x / x[-1])[:, None]
        path[:, 2] += 0.5 * 9.81 * x * (x[-1] - x)
        q[i0:i1 + 1, :3] += path - c
    return q


# --- mirroring: kicks are written for the right leg, the switch kick reuses them for the left ---

def _mirror_pose(p: dict) -> dict:
    out = {}
    for n, v in p.items():
        flip = n in ("y", "yaw", "roll", "torso") or n.endswith(("_roll", "_yaw"))
        n = n.replace("left_", "~").replace("right_", "left_").replace("~", "right_")
        out[n] = -v if flip else v
    return out


def _mirror_foot(f):
    return f and Foot(f.x, -f.y, -f.yaw, f.heel)


def _mirror(k: Key) -> Key:
    s = k.strike and replace(k.strike, link=k.strike.link.replace("right", "left"), angle=-k.strike.angle,
                             local=(k.strike.local[0], -k.strike.local[1], k.strike.local[2]))
    return replace(k, pose=_mirror_pose(k.pose), left=_mirror_foot(k.right), right=_mirror_foot(k.left), strike=s,
                   weight_on=1 - k.weight_on)


# --- the motions ---

def jab() -> Motion:
    fist = Strike("left_elbow_roll_link", (0.195, 0, 0), (1, 0, 0), 0.045, 1.12, 0.0)
    out = {"yaw": -50, "torso": -12, "x": 0.03, "pitch": 6, "left_shoulder_pitch": -100, "left_shoulder_roll": 5,
           "left_elbow_pitch": 80}
    push = replace(RIGHT, heel=15)
    return build("jab", "left_fist", [
        START,
        Key(0.14, {"yaw": -33, "torso": 14, "x": -0.03}, LEFT, RIGHT, weight_on=0.45),
        Key(0.32, out, LEFT, push, replace(fist, depth=0.08), 0.68),
        Key(0.60, {}, LEFT, RIGHT),
        Key(0.75, {}, LEFT, RIGHT),
    ])


def cross() -> Motion:
    fist = Strike("right_elbow_roll_link", (0.195, 0, 0), (1, 0, 0), 0.045, 1.12, 0.0)
    out = {"yaw": 0, "torso": 50, "x": 0.05, "z": 0.67, "pitch": 6, "right_shoulder_pitch": -100, "right_shoulder_roll": -5,
           "right_elbow_pitch": 80}
    pivot = replace(RIGHT, yaw=-5, heel=30)
    return build("cross", "right_fist", [
        START,
        Key(0.16, {"yaw": -42, "torso": 2, "x": -0.04}, LEFT, RIGHT, weight_on=0.4),
        Key(0.33, out | {"yaw": -18, "torso": 26, "x": 0.02, "z": 0.68, "right_shoulder_pitch": -75, "right_elbow_pitch": 20}, LEFT,
            replace(RIGHT, yaw=-28, heel=20), replace(fist, depth=-0.20), 0.55),
        Key(0.43, out, LEFT, pivot, replace(fist, depth=0.08), 0.65),
        Key(0.80, {}, LEFT, RIGHT),
        Key(1.00, {}, LEFT, RIGHT),
    ])


# Upper body while kicking with the right leg: left hand guards, right arm swings down for balance.
KICK_ARMS = {"left_shoulder_pitch": -55, "left_shoulder_roll": 15, "right_shoulder_pitch": 50,
             "right_shoulder_roll": -40, "right_elbow_pitch": 70, "torso": 0}


def _right_kick(t0: float, support: Foot, kick: Strike, chamber: dict, impact: dict, turn: float) -> list:
    """Chamber, cock the leg at target height, drive through the bag, re-chamber. `turn` is the final heading of the support foot."""
    half = replace(support, yaw=0.5 * (support.yaw + turn), heel=5)
    full = replace(support, yaw=turn, heel=5)
    # Starting the swing level with the target makes the shin sweep into the bag instead of rising past it.
    # The hips turn and lean gradually through the wind-up: the standing foot cannot supply a sudden twist.
    cocked = impact | {"yaw": impact["yaw"] - 15, "right_knee": 80}
    wind = {n: 0.5 * (chamber[n] + impact[n]) for n in ("yaw", "roll")}
    return [
        Key(t0 + 0.32, chamber | KICK_ARMS | wind, half, None),
        Key(t0 + 0.54, cocked | KICK_ARMS, replace(full, yaw=0.3 * support.yaw + 0.7 * turn), None,
            replace(kick, depth=-0.20, front_weight=0.005)),
        Key(t0 + 0.64, impact | KICK_ARMS, full, None, replace(kick, depth=0.10)),
        Key(t0 + 0.98, chamber | KICK_ARMS | wind, half, None),
    ]


def _shin(height, along, angle=50.0):
    return Strike("right_knee_link", (0.012, -0.004, along), (1, 0, 0), 0.045, height, angle)


CHAMBER = {"yaw": 5, "x": 0.08, "y": 0.06, "z": 0.70, "roll": -8, "right_hip_pitch": -60, "right_hip_roll": -25,
           "right_knee": 90, "right_ankle_pitch": 20}
KICKS = {
    "body": (_shin(0.80, -0.20), CHAMBER,
             {"yaw": 65, "x": 0.12, "y": 0.02, "z": 0.70, "roll": -25, "right_hip_pitch": -35, "right_hip_roll": -65,
              "right_knee": 25, "right_ankle_pitch": 35}),
    "head": (_shin(1.12, -0.25), CHAMBER | {"roll": -20, "right_hip_pitch": -65, "right_hip_roll": -60, "right_knee": 115},
             {"yaw": 70, "x": 0.12, "y": 0.02, "z": 0.71, "roll": -50, "right_hip_pitch": -40, "right_hip_roll": -80,
              "right_knee": 20, "right_ankle_pitch": 35}),
    "leg": (_shin(0.42, -0.18), CHAMBER | {"right_hip_pitch": -35, "right_knee": 65},
            {"yaw": 55, "x": 0.12, "y": 0.02, "z": 0.67, "roll": -5, "right_hip_pitch": -30, "right_hip_roll": -30,
             "right_knee": 20, "right_ankle_pitch": 30}),
}


def rear_kick(target: str) -> Motion:
    strike, chamber, impact = KICKS[target]
    return build(f"rear_kick_{target}", "right_shin", [
        START,
        Key(0.30, {"yaw": -25, "x": 0.06, "y": 0.05}, replace(LEFT, yaw=5), replace(RIGHT, heel=25), weight_on=0.9),
        *_right_kick(0.30, replace(LEFT, yaw=5), strike, chamber, impact, 60),
        Key(1.65, {"yaw": -30}, replace(LEFT, yaw=0), RIGHT, weight_on=0.75),
        Key(1.95, {}, LEFT, RIGHT),
        Key(2.10, {}, LEFT, RIGHT),
    ])


def switch_kick() -> Motion:
    # After the hop the right foot is in front and the left behind: a mirrored guard.
    front, back = _mirror_foot(LEFT), _mirror_foot(RIGHT)
    front = replace(front, x=front.x - 0.08, y=front.y - 0.04)
    strike, chamber, impact = KICKS["body"]
    kick = [_mirror(k) for k in _right_kick(0.68, _mirror_foot(replace(front, yaw=-5)), strike, chamber, impact, 60)]
    crouch = {"z": 0.665}
    air = {"yaw": 0, "z": 0.72, "left_hip_pitch": -25, "left_knee": 50, "left_ankle_pitch": -15,
           "right_hip_pitch": -35, "right_knee": 55, "right_ankle_pitch": -15}
    return build("switch_kick", "left_shin", [
        START,
        Key(0.16, crouch, LEFT, RIGHT),
        Key(0.24, {"yaw": -25, "z": 0.71}, replace(LEFT, heel=20), replace(RIGHT, heel=20)),
        Key(0.33, air),
        Key(0.42, {"yaw": 25, "z": 0.70}, replace(back, heel=20), front, weight_on=0.4),
        Key(0.68, {"yaw": 25, "x": 0.06, "y": -0.05}, replace(back, heel=25), replace(front, yaw=-5), weight_on=0.1),
        *kick,
        Key(2.02, {"yaw": -10, "x": 0.03}, LEFT, replace(front, yaw=-10), weight_on=0.5),
        Key(2.27, {"yaw": -25, "right_hip_pitch": -25, "right_knee": 55}, LEFT, None),
        Key(2.50, {}, LEFT, RIGHT, weight_on=0.6),
        Key(2.65, {}, LEFT, RIGHT),
    ])


@lru_cache
def all_motions() -> dict:
    ms = [jab(), cross(), switch_kick(), rear_kick("head"), rear_kick("leg")]
    return {m.name: m for m in ms}


def combo(motions: dict, finish: str) -> dict:
    """Jab, cross, switch kick, rear kick back to back; every motion starts and ends in the guard."""
    parts = [motions[n] for n in ("jab", "cross", "switch_kick", f"rear_kick_{finish}")]
    q = np.concatenate([m.q[:-1] for m in parts] + [parts[-1].q[-1:]])
    planted = np.concatenate([m.planted[:-1] for m in parts] + [parts[-1].planted[-1:]])
    index = np.concatenate([np.full(len(m.t) - 1, i) for i, m in enumerate(parts)] + [[3]])
    return {"q": q, "planted": planted, "strike_index": index}


def main():
    OUT.mkdir(exist_ok=True)
    motions, k = all_motions(), ik.body()
    for m in motions.values():
        target, into = strike_target(m.strike)
        np.savez_compressed(OUT / f"{m.name}.npz", rate=RATE, q=k.to_sim(m.q), planted=m.planted, part=m.part,
                            key_times=m.keys, strike_point=target, strike_direction=into)
        print(f"{m.name:16s} {m.t[-1]:.2f} s")
    for finish in ("head", "leg"):
        c = combo(motions, finish)
        np.savez_compressed(OUT / f"combo_{finish}.npz", rate=RATE, q=k.to_sim(c["q"]), planted=c["planted"],
                            strike_index=c["strike_index"])
        print(f"combo_{finish:10s} {(len(c['q']) - 1) / RATE:.2f} s")


if __name__ == "__main__":
    main()
