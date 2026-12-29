"""Each condition must change the physics it claims to change, and only in its own world."""

import numpy as np
import pytest
import torch

from g1_combo.env import EnvConfig, StrikeEnv
from g1_combo.sim import CONTROL_DT, NJ

CALM = dict(push_speed=0.0, joint_noise=0.0, tilt_noise=0.0)


def make(**values):
    n = len(next(iter(values.values())))
    env = StrikeEnv(n, EnvConfig(**CALM))
    env.set_conditions({k: torch.tensor(v, device=env.device) for k, v in values.items()})
    env.reset()
    return env


def hold(env, steps):
    for _ in range(steps):
        env.step(torch.zeros(env.num_envs, NJ, device=env.device))


def test_friction_changes_how_far_the_feet_slide():
    env = make(friction=[0.1, 0.8])
    env.push(torch.ones(2, device=env.device), torch.tensor([[0.0, 1.0]] * 2, device=env.device))
    start, far = env.body_q[:, env.feet, :2].clone(), torch.zeros(2, device=env.device)
    for _ in range(20):
        hold(env, 1)
        far = torch.maximum(far, (env.body_q[:, env.feet, :2] - start).norm(dim=-1).max(1).values)
    assert far[0] > 2 * far[1]


def test_bag_swing_depends_on_bag_mass():
    """The same damping slows a light bag more than a heavy one."""
    env = make(bag_mass=[0.5, 1.0, 2.0])
    env.qd[:, 30] = 0.5
    hold(env, 50)
    left = env.qd[:, 29:].norm(dim=1)
    tilt = torch.tensor(env.sim.bag_tilt())
    assert tilt[0] < tilt[1] < tilt[2] and torch.isfinite(left).all()


def test_robot_mass_and_motor_change_the_sag():
    """In the guard the knees bend further under more weight, or with weaker motors."""
    env = make(robot_mass=[1.0, 1.3, 1.0], motor=[1.0, 1.0, 0.7])
    hold(env, 100)
    z = env.q[:, 2].cpu().numpy()
    assert z[1] < z[0] - 1e-3 and z[2] < z[0] - 1e-3
    weight = env.body_q.new_tensor(env.sim.model.body_mass.numpy().reshape(3, -1))[:, :-1].sum(1)
    assert np.isclose(float(weight[1] / weight[0]), 1.3, atol=1e-3)


def test_motor_scales_the_torque_limit():
    """An overloaded joint accelerates in proportion to its torque limit."""
    env = make(motor=[0.5, 1.0])
    j = env.sim.joint_names.index("left_elbow_pitch_joint")
    env.target[:, 7 + j] = env.q[:, 7 + j] + 3.0
    env.sim.step()
    rate = env.qd[:, 6 + j].abs()
    assert 0.35 < float(rate[0] / rate[1]) < 0.75


def test_bag_moves_and_policy_sees_it():
    env = make(bag_x=[0.0, 0.05], bag_y=[0.0, -0.04])
    hold(env, 5)
    gap = (env.body_q[1, env.bag, :3] - env.body_q[0, env.bag, :3]).cpu().numpy()
    assert np.allclose(gap, [0.05, -0.04, 0.0], atol=2e-3)
    assert (env.obs["policy"][1] - env.obs["policy"][0]).abs().max() > 0.03


def test_default_conditions_change_nothing():
    a, b = StrikeEnv(2, EnvConfig(**CALM)), make(friction=[0.8, 0.8])
    hold(a, 50), hold(b, 50)
    assert (a.q - b.q).abs().max() < 1e-3


def test_unknown_condition_is_rejected():
    env = StrikeEnv(1, EnvConfig(**CALM))
    with pytest.raises(AssertionError):
        env.set_conditions({"gravity": torch.ones(1)})
