"""Phase 2 acceptance checks on the reference motions.

    python -m g1_combo.motion_checks     # writes outputs/motion_checks.json
"""

import json

import numpy as np

from g1_combo import ik, motions
from g1_combo.checks import OUT
from g1_combo.motions import BAG, BAG_RADIUS, RATE, SOLE_CENTRE

# Collision capsules: name -> (link, end, end, radius). Same surfaces as robot.py; boxes become capsules.
CAPSULES = {"head": ("torso_link", (0, 0, 0.41), (0, 0, 0.41), 0.09),
            "pelvis": ("pelvis", (0, -0.02, -0.07), (0, 0.02, -0.07), 0.055),
            "chest_left": ("torso_link", (-0.006, 0.05, 0.08), (-0.006, 0.05, 0.25), 0.06),
            "chest_right": ("torso_link", (-0.006, -0.05, 0.08), (-0.006, -0.05, 0.25), 0.06)}
for _s, _m in (("left", 1.0), ("right", -1.0)):
    CAPSULES |= {
        f"{_s}_fist": (f"{_s}_elbow_roll_link", (0.195, 0, 0), (0.195, 0, 0), 0.045),
        f"{_s}_forearm": (f"{_s}_elbow_roll_link", (-0.035, 0, 0), (0.125, 0, 0), 0.032),
        f"{_s}_shin": (f"{_s}_knee_link", (0.012, 0.004 * _m, -0.25), (0.012, 0.004 * _m, -0.05), 0.045),
        f"{_s}_foot": (f"{_s}_ankle_roll_link", (-0.04, 0, -0.005), (0.11, 0, -0.005), 0.03),
        f"{_s}_thigh": (f"{_s}_hip_yaw_link", (-0.03, 0, -0.16), (-0.03, 0, -0.04), 0.05)}


def _group(name):
    """Neighbouring parts that always touch share a group."""
    side = name.split("_")[0]
    if name in ("head", "chest_left", "chest_right", "pelvis"):
        return "trunk"
    return side + ("_arm" if "fist" in name or "forearm" in name else "_leg")


PAIRS = [(a, b) for i, a in enumerate(CAPSULES) for b in list(CAPSULES)[i + 1:]
         if _group(a) != _group(b) and not ("pelvis" in (a, b) and ("thigh" in a or "thigh" in b))]


def segment_distance(a0, a1, b0, b1):
    """Shortest distance between two batches of segments."""
    u, v, w = a1 - a0, b1 - b0, a0 - b0
    a, b, c = (u * u).sum(-1) + 1e-12, (u * v).sum(-1), (v * v).sum(-1) + 1e-12
    d, e = (u * w).sum(-1), (v * w).sum(-1)
    s = np.clip((b * e - c * d) / np.maximum(a * c - b * b, 1e-12), 0, 1)
    t = np.clip((b * s + e) / c, 0, 1)
    s = np.clip((b * t - d) / a, 0, 1)
    return np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1)


def capsules(rot, pos):
    k = ik.body()
    return {n: (pos[:, k.link[l]] + rot[:, k.link[l]] @ np.array(a, float),
                pos[:, k.link[l]] + rot[:, k.link[l]] @ np.array(b, float), r) for n, (l, a, b, r) in CAPSULES.items()}


def check(m: motions.Motion) -> dict:
    k = ik.body()
    rot, pos, *_ = k.fk(m.q)
    caps = capsules(rot, pos)
    vel = np.gradient(m.q, 1.0 / RATE, axis=0)

    # Bag: a static capsule, as if it had not moved yet.
    lo = np.array([BAG.x, BAG.y, BAG.bottom + BAG_RADIUS])
    hi = lo + (0, 0, 1.112 - 2 * BAG_RADIUS)
    bag_gap = {n: segment_distance(a, b, lo[None], hi[None]) - r - BAG_RADIUS for n, (a, b, r) in caps.items()}
    others = [n for n in bag_gap if n.split("_")[0] != m.part.split("_")[0] or ("fist" in m.part) != ("fist" in n or "forearm" in n)]
    limb = {m.part, m.part.split("_")[0] + ("_forearm" if "fist" in m.part else "_foot")}
    gap = np.min([bag_gap[n] for n in limb], axis=0)
    hit = int(np.argmax(gap < 0)) if (gap < 0).any() else None
    first = min(limb, key=lambda n: bag_gap[n][hit]) if hit is not None else None
    # Room between the striking limb and the bag before the final swing: a brush here would spoil the strike.
    before = max(1, hit - round(0.12 * RATE)) if hit is not None else len(gap)

    s, i = m.strike, k.link[m.strike.link]
    point = pos[:, i] + rot[:, i] @ np.array(s.local)
    speed = np.gradient(point, 1.0 / RATE, axis=0)
    target, into = motions.strike_target(s)

    margin = np.minimum(m.q - k.lower, k.upper - m.q)[:, 6:]
    fraction = np.abs(vel[:, 6:]) / k.speed
    pair = {p: segment_distance(*caps[p[0]][:2], *caps[p[1]][:2]) - caps[p[0]][2] - caps[p[1]][2] for p in PAIRS}
    worst = min(pair, key=lambda p: pair[p].min())

    slip, sink = 0.0, 0.0
    com = k.centre_of_mass(rot, pos)[0]
    balance = []
    for c, side in enumerate(("left", "right")):
        f = k.link[f"{side}_ankle_roll_link"]
        ball = pos[:, f] + rot[:, f] @ np.array(motions.BALL)
        for a, b in np.flatnonzero(np.diff(np.r_[0, m.planted[:, c].astype(int), 0])).reshape(-1, 2):
            slip = max(slip, float(np.linalg.norm((ball[a:b] - ball[a])[:, :2], axis=1).max()))
        for corner in ((0.137, 0.033, -0.034), (0.137, -0.033, -0.034), (-0.066, 0.033, -0.034), (-0.066, -0.033, -0.034)):
            sink = min(sink, float((pos[:, f] + rot[:, f] @ np.array(corner))[:, 2].min()))
        alone = m.planted[:, c] & ~m.planted[:, 1 - c]
        if alone.any():
            sole = pos[:, f] + rot[:, f] @ np.array([0.10 + SOLE_CENTRE, 0, -0.034])
            balance.append(np.linalg.norm((com - sole)[alone, :2], axis=1).max())
    return {
        "duration_s": float(m.t[-1]),
        "impact_time_s": None if hit is None else float(m.t[hit]),
        "first_contact": first,
        "impact_height_m": None if hit is None else float(point[hit, 2]),
        "impact_speed_m_s": None if hit is None else float(np.linalg.norm(speed[hit])),
        "speed_into_bag_m_s": None if hit is None else float(speed[hit] @ into),
        "aim_error_m": float(np.linalg.norm(point - target, axis=1).min()),
        "windup_to_bag_m": float(gap[:before].min()),
        "other_parts_to_bag_m": float(min(bag_gap[n].min() for n in others)),
        "closest_other_part": min(others, key=lambda n: bag_gap[n].min()),
        "limit_margin_deg": float(np.degrees(margin.min())),
        "limit_joint": k.names[int(margin.min(0).argmin())],
        "max_speed_fraction": float(fraction.max()),
        "speed_joint": k.names[int(fraction.max(0).argmax())],
        "self_clearance_m": float(pair[worst].min()),
        "closest_pair": list(worst),
        "closest_at_s": float(m.t[pair[worst].argmin()]),
        "foot_slip_m": slip,
        "foot_below_floor_m": sink,
        "one_leg_com_offset_m": float(max(balance)) if balance else None,
    }


def _smooth_derivative(x, sigma=0.012):
    """Time derivative after a light Gaussian blur, so curve joints do not show up as spikes."""
    r = np.arange(-round(4 * sigma * RATE), round(4 * sigma * RATE) + 1) / RATE
    w = np.exp(-0.5 * (r / sigma) ** 2)
    n = len(r) // 2
    pad = np.concatenate([np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)])
    y = np.apply_along_axis(lambda c: np.convolve(c, w / w.sum(), "valid"), 0, pad.reshape(len(pad), -1))
    return np.gradient(y.reshape(x.shape), 1.0 / RATE, axis=0)


def dynamics(m: motions.Motion) -> dict:
    """Motor torque needed to follow the motion, from Newton-Euler, ignoring the bag's impact force.

    Loads are only determined for limbs in the air and for a leg standing alone, so two-footed leg loads are
    skipped. Balance on one leg is judged by where the ground force would have to act: a robot can only follow
    exactly while that point is under the foot, so `off_balance_share` is the part of one-legged time it is not.
    """
    k = ik.body()
    rot, pos, axis, origin = k.fk(m.q)
    com = k.centre_of_mass(rot, pos)[1]
    rate = _smooth_derivative(m.q)
    omega = np.einsum("jl,fj,fjc->flc", k.affects & (np.arange(29) >= 3)[:, None], rate, axis)
    world_i = rot @ k.inertia @ np.swapaxes(rot, -1, -2)
    force = k.mass[None, :, None] * (_smooth_derivative(_smooth_derivative(com)) + (0, 0, 9.81))
    spin = _smooth_derivative(np.einsum("flij,flj->fli", world_i, omega))

    def moment(links, about):
        return (np.cross(com[:, links] - about[:, None], force[:, links]) + spin[:, links]).sum(1)

    worst = {"limb": (0.0, ""), "standing_leg": (0.0, "")}
    acc = _smooth_derivative(rate)
    off, single, load = 0, 0, 1.0
    for name, j in k.dof.items():
        down = k.affects[j]
        leg = next((s for s in ("left", "right") if name.startswith(s) and any(p in name for p in ("hip", "knee", "ankle"))), None)
        tau = np.einsum("fc,fc->f", axis[:, j], moment(down, origin[:, j]))
        ok, alone = np.ones(len(tau), bool), np.zeros(len(tau), bool)
        if leg:
            c = int(leg == "right")
            alone = m.planted[:, c] & ~m.planted[:, 1 - c]
            tau = np.where(alone, -np.einsum("fc,fc->f", axis[:, j], moment(~down, origin[:, j])), tau)
            ok = alone | ~m.planted[:, c]
        f = np.where(ok, np.abs(tau + k.armature[j - 6] * acc[:, j]) / k.effort[j - 6], 0.0)
        worst["limb"] = max(worst["limb"], (float(f[~alone].max()), name))
        if "ankle" not in name and alone.any():  # ankle load is the balance measure below
            worst["standing_leg"] = max(worst["standing_leg"], (float(f[alone].max()), name))
    for c, side in enumerate(("left", "right")):
        alone = m.planted[:, c] & ~m.planted[:, 1 - c]
        if not alone.any():
            continue
        i = k.link[f"{side}_ankle_roll_link"]
        ground = pos[:, i] * (1, 1, 0)
        mo, f = moment(np.ones(len(k.links), bool), ground), force.sum(1)
        cop = ground + np.stack([-mo[:, 1], mo[:, 0], 0 * mo[:, 0]], 1) / np.maximum(f[:, 2:3], 1.0)
        local = np.einsum("fji,fj->fi", rot[:, i], cop - pos[:, i])
        gap = np.hypot(np.maximum(np.abs(local[:, 0] - 0.036) - 0.1015, 0), np.maximum(np.abs(local[:, 1]) - 0.0327, 0))
        off, single = off + int((gap[alone] > 0.02).sum()), single + int(alone.sum())
        load = min(load, float(f[alone, 2].min() / (k.mass.sum() * 9.81)))
    return {"limb_torque_fraction": worst["limb"][0], "limb_torque_joint": worst["limb"][1],
            "standing_leg_torque_fraction": worst["standing_leg"][0], "standing_leg_joint": worst["standing_leg"][1],
            "off_balance_share": off / single if single else 0.0, "least_foot_load": load}


def replay(clips: dict) -> dict:
    """Physics playback with joint targets only and no balance control: the baseline RL has to beat."""
    from g1_combo.sim import CONTROL_DT, Sim

    k, names = ik.body(), list(clips)
    poses = [k.to_sim(m.q)[::round(CONTROL_DT * RATE)] for m in clips.values()]
    sim = Sim(len(names))
    fell, hits = [None] * len(names), [None] * len(names)
    for i in range(round(4.0 / CONTROL_DT)):
        sim.set_targets(np.array([p[min(i + 1, len(p) - 1), 7:] for p in poses]))
        sim.step()
        q, f = sim.joint_q(), sim.bag_force.numpy()
        up = 1 - 2 * (q[:, 3] ** 2 + q[:, 4] ** 2)
        for w in range(len(names)):
            if fell[w] is None and (up[w] < 0.3 or q[w, 2] < 0.4):
                fell[w] = (i + 1) * CONTROL_DT
            if hits[w] is None and f[w].max() > 0:
                hits[w] = sim.parts[int(f[w].argmax())]
    return {n: {"replay_first_contact": hits[w], "replay_falls_at_s": fell[w]} for w, n in enumerate(names)}


def main():
    clips = motions.all_motions()
    played = replay(clips)
    out = {n: check(m) | dynamics(m) | played[n] for n, m in clips.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / "motion_checks.json").write_text(json.dumps(out, indent=1))
    for key in next(iter(out.values())):
        print(f"{key:22s}", *(f"{v if not isinstance(v := r[key], float) else round(v, 3)!s:>24.24s}" for r in out.values()))


if __name__ == "__main__":
    main()
