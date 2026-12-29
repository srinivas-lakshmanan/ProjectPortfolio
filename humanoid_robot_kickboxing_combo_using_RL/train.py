"""Train a policy with PPO.

    .venv\\Scripts\\python train.py --run guard --tasks guard --iterations 300
    .venv\\Scripts\\python train.py --run jab --tasks guard jab --from-run guard

Progress: .venv\\Scripts\\tensorboard --logdir runs
"""

import argparse
import json
import time
from dataclasses import asdict

import torch
import warp as wp
from rsl_rl.runners import OnPolicyRunner

from g1_combo import policy
from g1_combo.env import COMBOS, TASKS, VARIATION, EnvConfig, StrikeEnv


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="folder name under runs/")
    p.add_argument("--tasks", nargs="+", choices=(*TASKS, *COMBOS), default=["guard"])
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--push", type=float, default=EnvConfig.push_speed, help="largest push [m/s]")
    p.add_argument("--vary", action="store_true", help="different friction, masses, motors and bag position per world")
    p.add_argument("--from-run", help="start from the newest checkpoint of another run")
    p.add_argument("--explore", type=float, help="reset the action noise to this level when starting from another run")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    folder = policy.RUNS / a.run
    if folder.exists() and any(folder.glob("model_*.pt")):
        p.error(f"{folder} already has checkpoints; choose another --run name")
    wp.config.quiet = True
    torch.manual_seed(a.seed)
    env = StrikeEnv(a.worlds, EnvConfig(tasks=tuple(a.tasks), push_speed=a.push, vary=VARIATION if a.vary else {}), seed=a.seed)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "env.json").write_text(json.dumps(asdict(env.settings), indent=1))
    runner = OnPolicyRunner(env, policy.ppo_config(), log_dir=str(folder), device=str(env.device))
    if a.from_run:
        # Weights only: the optimizer and iteration count start fresh.
        runner.load(str(policy.latest(a.from_run)), load_cfg={"actor": True, "critic": True}, map_location=str(env.device))
        runner.current_learning_iteration = None
        if a.explore:
            with torch.no_grad():
                runner.alg.actor.distribution.std_param.fill_(a.explore)
    t = time.time()
    # Staggered episode ends are produced by falls and the random start frames, so no artificial lengths are needed.
    runner.learn(a.iterations)
    print(f"finished {a.iterations} iterations in {(time.time() - t) / 60:.1f} min -> {folder}")


if __name__ == "__main__":
    main()
