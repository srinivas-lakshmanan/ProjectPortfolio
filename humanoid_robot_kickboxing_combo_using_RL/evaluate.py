"""Measure a policy against the baseline of holding the reference pose with no corrections.

    .venv\\Scripts\\python evaluate.py --run guard            # push recovery -> outputs/eval_guard.json
    .venv\\Scripts\\python evaluate.py --run jab --task jab    # strike success -> outputs/eval_jab.json
    .venv\\Scripts\\python evaluate.py --run combo --task combo_head
"""

import argparse
import json

import torch
import warp as wp

from g1_combo import policy
from g1_combo.checks import OUT
from g1_combo.env import COMBOS, TASKS, StrikeEnv
from g1_combo.sim import CONTROL_DT

PUSHES = (0.0, 0.3, 0.6, 0.9, 1.2)  # m/s
PUSH_TIMES = (1.0, 3.0, 5.0)  # s


def push_recovery(env: StrikeEnv, act) -> dict:
    """Share of robots still standing after three pushes in evenly spread directions."""
    n = env.num_envs
    speed = torch.tensor(PUSHES, device=env.device).repeat(n // len(PUSHES) + 1)[:n]
    angle = torch.arange(n, device=env.device) * 2.399963  # golden angle: even coverage for every push size
    env.rng.manual_seed(1)
    obs, _ = env.reset()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    times = [round(t / CONTROL_DT) for t in PUSH_TIMES]
    drift = torch.zeros(n, device=env.device)
    for i in range(env.max_episode_length - 1):
        if i in times:
            a = angle + 2.1 * times.index(i)
            env.push(torch.ones(n, device=env.device), torch.stack([a.cos(), a.sin()], 1) * speed[:, None])
        obs, *_ = env.step(act(obs))
        alive &= ~env.last["fell"]
        drift = torch.where(alive, (env.q[:, :2] - env._reference()[0][:, :2]).norm(dim=1), drift)
    return _by_push(alive, drift, speed)


def _by_push(alive, drift, speed):
    out = {}
    for p in PUSHES:
        here = torch.isclose(speed, torch.tensor(p, device=speed.device))
        up = here & alive
        out[f"{p:.1f} m/s"] = {"standing": round(float(alive[here].float().mean()), 3),
                               "end_drift_m": round(float(drift[up].mean()), 3) if up.any() else None}
    return out


def strike_success(env: StrikeEnv, act) -> dict:
    """One full attempt per robot, from the guard to 1.5 s after the strike.

    Landed: the right limb touched the bag first, within 10 cm of the target height, moving into it at over 1 m/s.
    Success: landed, never fell, and no joint exceeded its speed limit on the way to the bag.
    """
    env.rng.manual_seed(1)
    obs, _ = env.reset()
    n = env.num_envs
    open_ = torch.ones(n, dtype=torch.bool, device=env.device)
    result = {k: torch.zeros(n, device=env.device) for k in ("fell", "landed", "touched", "hit_speed", "hit_height", "top_speed")}
    peak = torch.zeros(n, device=env.device)
    for _ in range(env.max_episode_length + 1):
        obs, _, done, _ = env.step(act(obs))
        peak = torch.where(open_, torch.maximum(peak, env.bag_force.max(1).values), peak)
        now = done.bool() & open_
        for k in result:
            result[k] = torch.where(now, env.last[k].float(), result[k])
        open_ &= ~now
    assert not open_.any(), "every attempt must finish"
    landed, fell, touched = (result[k].bool() for k in ("landed", "fell", "touched"))

    def middle(x, mask):
        return round(float(x[mask].median()), 3) if mask.any() else None

    return {"success": round(float((landed & ~fell & (result["top_speed"] <= 1.0)).float().mean()), 3), "landed": round(float(landed.float().mean()), 3),
            "fell": round(float(fell.float().mean()), 3), "over_speed_limit": round(float((result["top_speed"] > 1.0).float().mean()), 3),
            "median_top_joint_speed": middle(result["top_speed"], touched),
            "touched_bag": round(float(touched.float().mean()), 3),
            "median_speed_into_bag_m_s": middle(result["hit_speed"], landed),
            "median_height_m": middle(result["hit_height"], landed), "median_peak_force_N": middle(peak, landed)}


def run_combo(env: StrikeEnv, act, push=None):
    """One full combo per robot, from the guard to 3 s after the last strike.

    push: speed [worlds, m/s] of three sudden pushes, one at a random moment in each 2 s of the combo.
    Returns the outcome of each strike {name: [worlds, 4]}, who fell, and when each attempt ended.
    """
    env.rng.manual_seed(1)
    obs, _ = env.reset()
    n = env.num_envs
    open_ = torch.ones(n, dtype=torch.bool, device=env.device)
    fell, end = torch.zeros_like(open_), torch.zeros(n, device=env.device)
    record = {k: torch.zeros_like(v) for k, v in env.record.items()}
    period = round(2.0 / CONTROL_DT)
    when = (env._uniform((n, 3), 0, 1) * period).long()
    angle = env._uniform((n, 3), 0, 2 * torch.pi)
    for i in range(env.max_episode_length + 1):
        if push is not None and i < 3 * period:
            k = i // period
            env.push((when[:, k] == i % period).float(),
                     torch.stack([angle[:, k].cos(), angle[:, k].sin()], 1) * push[:, None])
        obs, _, done, _ = env.step(act(obs))
        now = done.bool() & open_
        fell |= now & env.last["fell"]
        end = torch.where(now, torch.tensor((i + 1) * CONTROL_DT, device=env.device), end)
        for k in record:
            record[k] = torch.where(now[:, None], env.last["record"][k], record[k])
        open_ &= ~now
    assert not open_.any(), "every attempt must finish"
    return record, fell, end


def combo_success(env: StrikeEnv, act) -> dict:
    """Each strike is judged as in `strike_success`, on its first touch of the bag after the previous strike ended.

    Success: all four landed within the joint speed limits, and the robot is still standing at the end.
    """
    record, fell, end = run_combo(env, act)
    clean = record["landed"].bool() & (record["top_speed"] <= 1.0)
    share = lambda x: round(float(x.float().mean()), 3)
    strikes = {}
    for j, name in enumerate(COMBOS[env.settings.tasks[0]]):
        hit = record["landed"][:, j].bool()
        strikes[name] = {"clean": share(clean[:, j]), "touched": share(record["touched"][:, j])} | {
            f"median_{k}": round(float(record[k][hit, j].median()), 3) if hit.any() else None
            for k in ("hit_speed", "hit_height", "top_speed", "peak_force")}
    return {"success": share(clean.all(1) & ~fell), "all_landed": share(record["landed"].bool().all(1)),
            "standing_3s_later": share(~fell), "median_fall_time_s": round(float(end[fell].median()), 2) if fell.any() else None,
            "strikes": strikes}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--task", choices=(*TASKS, *COMBOS), default="guard")
    p.add_argument("--worlds", type=int, default=1000)
    a = p.parse_args()
    wp.config.quiet = True
    env = StrikeEnv(a.worlds, policy.saved_env_config(a.run, tasks=(a.task,), push_speed=0.0, start_anywhere=False, vary={}))
    checkpoint = policy.latest(a.run)
    measure = push_recovery if a.task == "guard" else combo_success if a.task in COMBOS else strike_success
    out = {"checkpoint": checkpoint.name, "task": a.task, "worlds": a.worlds,
           "no_policy": measure(env, lambda obs: torch.zeros(a.worlds, 23, device=env.device)),
           "policy": measure(env, policy.load(env, checkpoint))}
    OUT.mkdir(exist_ok=True)
    name = a.run if a.task in ("guard", a.run) else f"{a.run}_{a.task}"
    (OUT / f"eval_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
