"""PPO settings, and loading a trained policy."""

import json
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from g1_combo.env import EnvConfig, StrikeEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"


def ppo_config() -> dict:
    mlp = {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": True}
    return {
        "num_steps_per_env": 24,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "critic"]},
        "actor": mlp | {"distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.6}},
        "critic": dict(mlp),
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "clip_param": 0.2, "gamma": 0.99,
            "lam": 0.95, "value_loss_coef": 1.0, "entropy_coef": 0.003, "learning_rate": 1.0e-3,
            "max_grad_norm": 1.0, "schedule": "adaptive", "desired_kl": 0.01,
        },
        "logger": "tensorboard",
    }


def latest(run: str) -> Path:
    files = sorted((RUNS / run).glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        raise FileNotFoundError(f"no checkpoints in {RUNS / run}")
    return files[-1]


def saved_env_config(run: str, **changes) -> EnvConfig:
    c = json.loads((RUNS / run / "env.json").read_text()) | changes
    return EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in c.items()})


def load(env: StrikeEnv, checkpoint: Path):
    """The trained policy without exploration noise: observations -> actions."""
    runner = OnPolicyRunner(env, ppo_config(), log_dir=None, device=str(env.device))
    runner.load(str(checkpoint), map_location=str(env.device))
    model = runner.get_inference_policy(str(env.device))

    def act(obs):
        with torch.inference_mode():
            return model(obs)

    return act
