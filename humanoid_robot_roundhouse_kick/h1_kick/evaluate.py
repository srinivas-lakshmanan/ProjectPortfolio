"""Check a motion under disturbances and at a finer timestep, and plot the nominal run.

    python -m h1_kick.evaluate --motion kick
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

from h1_kick import motion, robot
from h1_kick.sim import CONTROL_DT, Rollout

OUT = Path(__file__).resolve().parents[1] / "outputs"


def limits(sim):
    return sim.model.joint_limit_lower.numpy()[6:25], sim.model.joint_limit_upper.numpy()[6:25]


def success(m):
    """Struck with the kicking leg, bag moved, both feet down and upright for the last second,
    joint speeds within limits and joint stops respected to 2 degrees."""
    n = np.maximum(m["end_n"], 1)
    return ((m["fall_t"] > 1e3) & (m["hit_t"] < 1e3) & (m["hit_sweep"] > 1) & (np.degrees(m["swing"]) > 5)
            & (m["over_speed"] <= 1.0) & (m["over_range"] < 0.035)
            & (m["end_feet"] / n < 0.02) & (m["end_tilt"] / n < 0.05))


def trials(z, n, duration, push, pos, substeps=2, seed=0, bag_mass=30.0):
    sim = Rollout(n, duration, robot.BagConfig(mass=bag_mass), substeps=substeps)
    knots, times, gains, base = motion.decode(np.repeat(z[None], n, 0), limits(sim))
    rng = np.random.default_rng(seed)
    base = base + rng.normal(0, 1, (n, 4)) * [pos, pos, 0, 2 * pos]
    noise = np.c_[rng.normal(0, push, (n, 2)), rng.uniform(0.2, duration - 1.5, n)] if push else np.zeros((n, 3))
    sim.reset(knots, times, gains, base, 0.0, noise)
    return sim.run()


def trace(z, duration=6.0, bag_mass=30.0):
    """Nominal run with per-step logging of one world."""
    sim = Rollout(1, duration, robot.BagConfig(mass=bag_mass))
    knots, times, gains, base = motion.decode(z, limits(sim))
    sim.reset(knots, times, gains, base)
    m, b = sim.model, sim.scene.body
    ke, kd, lim = (x.numpy()[6:25] for x in (m.joint_target_ke, m.joint_target_kd, m.joint_effort_limit))
    com, inertia = m.body_com.numpy()[b["heavy_bag"]], m.body_inertia.numpy()[b["heavy_bag"]][0, 0]
    arm = -com[2]
    log = {k: [] for k in ("t", "speed", "foot_z", "pelvis_z", "tilt", "swing", "bag_l", "tau", "bag_w", "bag_up", "yaw", "support")}
    for i in range(sim.steps):
        sim.step()
        q, qd = sim.s0.body_q.numpy(), sim.s0.body_qd.numpy()
        jq, jqd = sim.s0.joint_q.numpy()[7:26], sim.s0.joint_qd.numpy()[6:25]
        up = lambda k: np.array(wp.quat_rotate(wp.quat(*map(float, q[k, 3:])), wp.vec3(0, 0, 1)))
        fx = np.array(wp.quat_rotate(wp.quat(*map(float, q[0, 3:])), wp.vec3(1, 0, 0)))
        bag_up, w = up(b["heavy_bag"]), qd[b["heavy_bag"], 3:]
        log["t"].append((i + 1) * CONTROL_DT)
        log["speed"].append(np.linalg.norm(qd[b["right_ankle_link"], :3]))
        log["foot_z"].append(q[b["right_ankle_link"], 2] - 0.062)
        log["pelvis_z"].append(q[0, 2])
        log["tilt"].append(np.degrees(np.arccos(np.clip(up(0)[2], -1, 1))))
        log["yaw"].append(np.degrees(np.arctan2(fx[1], fx[0])))
        log["swing"].append(np.degrees(np.arccos(np.clip(bag_up[2], -1, 1))))
        log["bag_l"].append((inertia + bag_mass * arm**2) * w[:2])
        log["bag_w"].append(w[:2])
        log["bag_up"].append(bag_up)
        log["tau"].append(np.clip(ke * (sim.control.joint_target_q.numpy()[7:26] - jq) - kd * jqd, -lim, lim) / lim)
        log["support"].append(float(np.abs(sim.s0.body_f.numpy()[: b["heavy_bag"]]).max()))
    log = {k: np.array(v) for k, v in log.items()}
    # Contact torque on the bag about its pivot = dL/dt - gravity torque + damping torque.
    dl = np.gradient(log["bag_l"], CONTROL_DT, axis=0)
    r = -arm * log["bag_up"]
    grav = np.cross(r, [0, 0, -9.81 * bag_mass])[:, :2]
    torque = np.linalg.norm(dl - grav + sim.bag.damping * log["bag_w"], axis=1)
    mt = {k: v[0] for k, v in sim.metrics().items()}
    pivot_z = m.body_q.numpy()[b["heavy_bag"], 2]
    log["force"] = torque / max(pivot_z - mt["hit_pos"][2], 0.3)
    return log, mt, times[0]


def plot(log, mt, times, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.titlecolor": "#0b0b0b", "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb"})
    legs = np.abs(log["tau"][:, :11]).max(1) * 100
    panels = [("Kicking-foot speed (m/s)", log["speed"]), ("Kicking-foot height (m)", log["foot_z"]),
              ("Force on bag, 10 ms average (N)", log["force"]), ("Bag swing (deg)", log["swing"]),
              ("Pelvis tilt from vertical (deg)", log["tilt"]), ("Busiest leg/waist motor (% of torque limit)", legs)]
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharex=True)
    for ax, (title, y) in zip(axes.flat, panels):
        ax.plot(log["t"], y, color="#2a78d6", lw=1.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.set_ylim(bottom=0)
        if mt["hit_t"] < 1e3:
            ax.axvline(mt["hit_t"], color="#898781", lw=1, ls="--")
    if mt["hit_t"] < 1e3:
        axes[0, 0].annotate("impact", (mt["hit_t"], axes[0, 0].get_ylim()[1]), xytext=(4, -10),
                            textcoords="offset points", color="#52514e")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)", color="#52514e")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--motion", default="kick")
    p.add_argument("--n", type=int, default=512)
    a = p.parse_args()
    wp.config.quiet = True
    z = np.load(OUT / f"{a.motion}.npz")["mean"]
    log, mt, times = trace(z)
    plot(log, mt, times, OUT / f"{a.motion}_plots.png")
    rate = lambda **k: float(success(trials(z, a.n, 6.0, **k)).mean())
    hit = int(mt["hit_t"] / CONTROL_DT) if mt["hit_t"] < 1e3 else 0
    w = slice(max(hit - 3, 0), hit + 25)
    r = {
        "nominal_success": bool(success({k: np.array([v]) for k, v in mt.items()})[0]),
        "seconds_upright_after_impact": float(min(mt["fall_t"], 6.0) - mt["hit_t"]),
        "max_external_support_force": float(log["support"].max()),
        "impact_time_s": float(mt["hit_t"]), "impact_height_m": float(mt["hit_pos"][2]),
        "impact_speed_m_s": float(np.linalg.norm(mt["hit_vel"])), "impact_sweep_speed_m_s": float(mt["hit_sweep"]),
        "peak_force_10ms_avg_N": float(log["force"][w].max()), "impulse_N_s": float(log["force"][w].sum() * CONTROL_DT),
        "bag_swing_deg": float(np.degrees(mt["swing"])), "min_leg_clearance_m": float(mt["legs_gap"]),
        "min_other_body_to_bag_m": float(mt["body_gap"]), "body_rotation_deg": float(np.degrees(mt["yaw_max"])),
        "max_joint_speed_fraction": float(mt["over_speed"]), "max_past_joint_stop_rad": float(mt["over_range"]),
        "max_torque_fraction": float(np.abs(log["tau"]).max()),
        "success_repeat_no_noise": rate(push=0, pos=0),
        "success_1cm_1deg": rate(push=0, pos=0.01),
        "success_1cm_1deg_and_15N_push": rate(push=15, pos=0.01),
        "success_half_timestep": rate(push=0, pos=0.0, substeps=4),
        "success_half_timestep_1cm": rate(push=0, pos=0.01, substeps=4),
    }
    (OUT / f"{a.motion}_eval.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
