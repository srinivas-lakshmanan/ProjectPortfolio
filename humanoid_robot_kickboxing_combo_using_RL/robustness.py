"""How well a policy throws the combo when the world differs from the one it was first trained in.

    .venv\\Scripts\\python robustness.py --run combo2 --task combo_head   # -> outputs/robustness_combo2_combo_head.json

Each condition is changed on its own over a range, then all together ("mixed", with pushes too).
"""

import argparse
import json

import torch
import warp as wp

from evaluate import run_combo
from g1_combo import policy
from g1_combo.checks import OUT
from g1_combo.env import COMBOS, StrikeEnv
from g1_combo.sim import CONDITIONS

SWEEPS = {
    "friction": (0.3, 0.4, 0.5, 0.6, 0.8, 1.1),
    "robot_mass": (0.8, 0.9, 1.0, 1.1, 1.2),
    "bag_mass": (0.5, 0.7, 1.0, 1.5, 2.0),
    "motor": (0.7, 0.8, 0.9, 1.0, 1.1),
    "bag_x": (-0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10),
    "bag_y": (-0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10),
    "push": (0.0, 0.3, 0.6, 0.9),
}
# Everything at once. Keep these fixed, so that policies trained at different times can be compared.
MIXED = {"friction": (0.5, 1.1), "robot_mass": (0.9, 1.1), "bag_mass": (0.7, 1.5), "motor": (0.85, 1.1),
         "bag_x": (-0.05, 0.05), "bag_y": (-0.05, 0.05), "push": (0.0, 0.5)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--task", choices=COMBOS, default="combo_head")
    p.add_argument("--each", type=int, default=60, help="trials per single condition")
    p.add_argument("--mixed", type=int, default=1500, help="trials with everything varied")
    a = p.parse_args()
    wp.config.quiet = True
    cells = [(k, x) for k, xs in SWEEPS.items() for x in xs]
    swept = len(cells) * a.each
    n = swept + a.mixed
    env = StrikeEnv(n, policy.saved_env_config(a.run, tasks=(a.task,), push_speed=0.0, start_anywhere=False, vary={}))
    gen = torch.Generator(device=env.device).manual_seed(7)
    value = {k: torch.full((n,), x, device=env.device) for k, x in {**CONDITIONS, "push": 0.0}.items()}
    for i, (k, x) in enumerate(cells):
        value[k][i * a.each:(i + 1) * a.each] = x
    for k, (lo, hi) in MIXED.items():
        value[k][swept:] = torch.rand(a.mixed, generator=gen, device=env.device) * (hi - lo) + lo
    push = value.pop("push")
    env.set_conditions(value)
    record, fell, _ = run_combo(env, policy.load(env, policy.latest(a.run)), push)
    clean = record["landed"].bool() & (record["top_speed"] <= 1.0)
    good = clean.all(1) & ~fell

    def score(s):
        share = lambda x: round(float(x[s].float().mean()), 3)
        return {"success": share(good), "standing": share(~fell),
                "strikes": {t: share(clean[:, j]) for j, t in enumerate(COMBOS[a.task])}}

    out = {"run": a.run, "task": a.task, "trials_each": a.each, "trials_mixed": a.mixed,
           "mixed_ranges": MIXED, "mixed": score(slice(swept, n))}
    for k, xs in SWEEPS.items():
        out[k] = {str(x): score(slice(i * a.each, (i + 1) * a.each)) for i, c in enumerate(cells) if c[0] == k for x in [c[1]]}
    # Which condition hurts most when everything varies: success in the lowest, middle and highest third of each.
    out["mixed_thirds"] = {}
    for k, v in {**value, "push": push}.items():
        order = v[swept:].argsort() + swept
        out["mixed_thirds"][k] = [round(float(good[t].float().mean()), 3) for t in order.tensor_split(3)]
    OUT.mkdir(exist_ok=True)
    (OUT / f"robustness_{a.run}_{a.task}.json").write_text(json.dumps(out, indent=1))
    print("MIXED", out["mixed"])
    for k in SWEEPS:
        print("SWEEP", f"{k:11s}", "  ".join(f"{x}:{r['success']:.0%}" for x, r in out[k].items()))
    print("THIRDS", out["mixed_thirds"])


if __name__ == "__main__":
    main()
