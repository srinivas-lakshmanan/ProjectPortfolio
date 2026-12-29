"""Phase 1 acceptance checks.

    python -m g1_combo.checks              # all physics checks, writes outputs/scene_checks.json
    python -m g1_combo.checks --bench 4096 # simulation throughput
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

from g1_combo import robot, stance
from g1_combo.bag import BagConfig, bag_meshes, swing_inertia
from g1_combo.sim import CONTROL_DT, SUBSTEPS, Sim

OUT = Path(__file__).resolve().parents[1] / "outputs"

# striker -> (link, collider centre in the link frame, how far it extends toward the bag, target height)
STRIKER = {}
for _s, _m in (("left", 1.0), ("right", -1.0)):
    STRIKER[f"{_s}_fist"] = (f"{_s}_elbow_roll_link", (0.195, 0.0, 0.0), 0.045, 1.15)
    STRIKER[f"{_s}_shin"] = (f"{_s}_knee_link", (0.012, 0.004 * _m, -0.15), 0.045, 0.80)
    STRIKER[f"{_s}_instep"] = (f"{_s}_ankle_roll_link", (0.05, 0.0, 0.004), 0.070, 0.45)
PROBE_SPEED = 2.0  # m/s
PROBE_GAP = 0.06  # m, so nothing may touch the bag during the first 20 ms step


def probe_pose(part: str, bag: BagConfig) -> np.ndarray:
    """The robot in mid-air with `part` leading, `PROBE_GAP` short of the bag surface at its target height."""
    kin = stance.kinematics()
    side, kind = part.split("_")
    m = 1.0 if side == "left" else -1.0
    q = np.zeros(30)
    q[3:7] = stance.yaw_quat(0.0)

    def put(joint, v):
        q[7 + kin.names.index(f"{side}_{joint}_joint")] = v

    if kind == "fist":
        put("shoulder_pitch", -np.pi / 2)
        put("elbow_pitch", np.pi / 2)
    else:  # leg raised sideways and swung slightly ahead of the body, as at the end of a roundhouse
        put("hip_roll", 1.4 * m)
        q[3:7] = stance.yaw_quat(np.radians(-20.0) * m)
    if kind == "instep":  # toes pointed
        put("ankle_pitch", 0.7)
    link, local, extent, height = STRIKER[part]
    x = kin.fk(q)[kin.body[link]]
    centre = x[:3] + stance.rotate(x[3:], local)
    gap = bag_meshes(bag.scale)[1]["radius"] + extent + PROBE_GAP
    q[:3] = np.array([bag.x - gap, bag.y, height]) - centre
    return q


def check_hold(substeps: int, seconds: float = 10.0) -> dict:
    """The guard, on joint motors only, with no balancing feedback."""
    sim = Sim(1, substeps=substeps)
    q0 = sim.joint_q()[0]
    names = np.array(sim.joint_names)
    limit = sim.model.joint_effort_limit.numpy()[6:29]
    ke, kd = sim.model.joint_target_ke.numpy()[6:29], sim.model.joint_target_kd.numpy()[6:29]
    tilt = torque = touch = 0.0
    for _ in range(round(seconds / CONTROL_DT)):
        sim.step()
        q, qd = sim.joint_q()[0], sim.joint_qd()[0]
        tilt = max(tilt, np.degrees(np.arccos(np.clip(stance.rotate(q[3:7], [0, 0, 1.0])[2], -1, 1))))
        torque = max(torque, (np.abs(ke * (q0[7:30] - q[7:30]) - kd * qd[6:29]) / limit).max())
        touch = max(touch, float(sim.bag_force.numpy().max()))
    err = np.abs(q[7:30] - q0[7:30])
    return {"finite": bool(np.isfinite(q).all()), "max_tilt_deg": float(tilt), "pelvis_z": float(q[2]),
            "drift_m": float(np.linalg.norm(q[:2] - q0[:2])), "end_max_joint_speed": float(np.abs(qd[6:29]).max()),
            "max_sag_rad": float(err.max()), "max_sag_joint": str(names[err.argmax()]),
            "max_torque_fraction": float(torque), "bag_force_N": touch}


def check_strikes(substeps: int) -> dict:
    """Fly each striking surface into the bag and compare the measured impulse with the bag's motion."""
    bag = BagConfig()
    sim = Sim(len(robot.STRIKERS), bag, substeps=substeps)
    qd = np.zeros(29)
    qd[0] = PROBE_SPEED
    sim.reset(np.array([probe_pose(p, bag) for p in robot.STRIKERS]), qd)
    n = len(robot.STRIKERS)
    first, peak = [None] * n, np.zeros(n)
    impulse, momentum, restoring = np.zeros((n, len(sim.parts))), np.zeros(n), np.zeros(n)
    inertia, arm = swing_inertia(bag)
    pivot_z = bag.bottom - bag_meshes(bag.scale)[1]["bottom"]
    for i in range(20):  # 0.4 s: later, the tumbling robot hits the bag again
        sim.step()
        f = sim.bag_force.numpy()
        for w in range(n):
            if first[w] is None and f[w].max() > 0:
                first[w] = sim.parts[int(f[w].argmax())]
        if i == 0:
            clear = f.max(1) == 0
        if i < 10:  # the first 0.2 s: the hit itself
            peak = np.maximum(peak, f.max(1))
            impulse += sim.bag_impulse.numpy()
            rate = np.linalg.norm(sim.joint_qd()[:, 29:31], axis=1)
            # Gravity and damping pull the bag back while it is being pushed.
            restoring += (bag.mass * 9.81 * arm * np.sin(sim.bag_tilt()) + bag.damping * rate) * CONTROL_DT
            momentum = inertia * rate + restoring
    tilt = np.degrees(sim.bag_tilt())
    out = {}
    for w, p in enumerate(robot.STRIKERS):
        lever = pivot_z - STRIKER[p][3]
        out[p] = {"starts_clear": bool(clear[w]), "first_contact": first[w], "peak_force_N": float(peak[w]), "impulse_Ns": float(impulse[w].sum()),
                  "bag_tilt_at_0.4s_deg": float(tilt[w]),
                  "impulse_vs_bag_momentum": float(impulse[w].sum() * lever / max(momentum[w], 1e-9))}
    return out


def check_bag(substeps: int) -> dict:
    """Release the bag from 8 degrees and compare its period and decay with a damped pendulum."""
    bag = BagConfig()
    sim = Sim(1, bag, substeps=substeps)
    a = np.radians(8.0)
    sim.reset(bag_q=[np.sin(a / 2), 0.0, 0.0, np.cos(a / 2)])  # sideways, clear of the robot
    angle = []
    for _ in range(1000):
        sim.step()
        q = sim.joint_q()[0, 30:34]
        angle.append(2.0 * np.arctan2(q[0], q[3]))
    angle = np.array(angle)
    up = [i + angle[i] / (angle[i] - angle[i + 1]) for i in range(len(angle) - 1) if angle[i] < 0 <= angle[i + 1]]
    inertia, arm = swing_inertia(bag)
    w0, rate = np.sqrt(bag.mass * 9.81 * arm / inertia), bag.damping / (2 * inertia)
    return {"period_s": float(np.diff(up)[:3].mean() * CONTROL_DT),
            "expected_period_s": float(2 * np.pi / np.sqrt(w0**2 - rate**2)),
            "swing_after_10s_deg": float(np.degrees(np.abs(angle[450:550]).max())),
            "swing_after_20s_deg": float(np.degrees(np.abs(angle[-100:]).max())),
            "expected_after_10s_deg": float(8.0 * np.exp(-rate * 9.0))}


def bench(worlds: int) -> dict:
    """Throughput with half the robots in guard and half falling after a strike."""
    bag = BagConfig()
    sim = Sim(worlds, bag)
    probes = [probe_pose(p, bag) for p in robot.STRIKERS]
    q = np.array([stance.guard() if w % 2 else probes[(w // 2) % 6] for w in range(worlds)])
    qd = np.zeros((worlds, 29))
    qd[::2, 0] = PROBE_SPEED
    sim.reset(q, qd)
    wp.synchronize()
    t = time.perf_counter()
    for _ in range(100):
        sim.step()
    wp.synchronize()
    t = time.perf_counter() - t
    d = wp.get_device()
    return {"worlds": worlds, "control_steps_per_s": round(worlds * 100 / t), "finite": bool(np.isfinite(sim.joint_q()).all()),
            "gpu_gb_in_use": round((d.total_memory - d.free_memory) / 1e9, 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=int, default=0, metavar="WORLDS")
    a = p.parse_args()
    wp.config.quiet = True
    if a.bench:
        print(json.dumps(bench(a.bench)))
        return
    result = {}
    for label, n in (("timestep_5ms", SUBSTEPS), ("timestep_2.5ms", 2 * SUBSTEPS)):
        result[label] = {"hold": check_hold(n), "strikes": check_strikes(n), "bag": check_bag(n)}
    OUT.mkdir(exist_ok=True)
    (OUT / "scene_checks.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
