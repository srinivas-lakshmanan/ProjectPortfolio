import numpy as np
import pytest
import torch

from g1_combo import checks, motion_checks, ik
from g1_combo.env import COMBOS, EnvConfig, StrikeEnv, TASKS
from g1_combo.sim import CONTROL_DT

STRIKES = tuple(t for t in TASKS if t != "guard")
CALM = dict(push_speed=0.0, joint_noise=0.0, tilt_noise=0.0)


@pytest.fixture(scope="module")
def env():
    return StrikeEnv(64, EnvConfig(tasks=TASKS))


def test_random_actions_stay_finite(env):
    gen = torch.Generator(device=env.device).manual_seed(0)
    dones = 0
    for _ in range(150):
        obs, r, d, extras = env.step(torch.randn(64, 23, generator=gen, device=env.device))
        assert torch.isfinite(r).all() and all(torch.isfinite(v).all() for v in obs.values())
        dones += int(d.sum())
    assert dones > 0  # flailing robots fall and are restarted


def test_zero_action_holds_guard():
    env = StrikeEnv(4, EnvConfig(**CALM))
    total = torch.zeros(4, device=env.device)
    for i in range(env.max_episode_length):
        _, r, d, extras = env.step(torch.zeros(4, 23, device=env.device))
        total += r
        assert not env.last["fell"].any()
    assert extras["time_outs"].all()
    assert (total / env.max_episode_length > 0.8).all()


def test_reset_velocity_matches_reference():
    """Starting mid-motion must launch every link at the reference velocity (checks Newton's twist convention)."""
    env = StrikeEnv(64, EnvConfig(tasks=("switch_kick", "rear_kick_head"), **CALM))
    _, _, now = env._reference()
    before, after = (env._reference(k)[2] for k in (0, 1))
    env.frame -= 1
    earlier = env._reference()[2]
    env.frame += 1
    ok = env.frame > 0
    want = ((after - earlier) / (2 * CONTROL_DT))[ok]
    com = env.body_com[:, env.links]
    x, v = env.body_q[:, env.links], env.body_qd[:, env.links]
    from g1_combo.env import quat_rotate
    got = (v[..., :3] - torch.linalg.cross(v[..., 3:], quat_rotate(x[..., 3:], com)))[ok]
    assert want.norm(dim=-1).max() > 1.0
    assert (got - want).norm(dim=-1).median() < 0.05
    assert (x[..., :3] - now).norm(dim=-1).max() < 1e-3


def test_only_finished_worlds_reset():
    env = StrikeEnv(8, EnvConfig(**CALM))
    for _ in range(5):
        env.step(torch.zeros(8, 23, device=env.device))
    env.q[3, 2] = 0.2  # drop one robot
    kept = env.episode_length_buf.clone()
    env.step(torch.zeros(8, 23, device=env.device))
    assert env.last["fell"].tolist() == [i == 3 for i in range(8)]
    assert env.episode_length_buf[3] == 0
    assert (env.episode_length_buf[[0, 1, 2, 4, 5, 6, 7]] == kept[0] + 1).all()


def test_strike_bonus_needs_the_right_limb():
    """Fly the left fist into the bag: it must count for the jab and not for the cross."""
    env = StrikeEnv(2, EnvConfig(tasks=("jab", "cross"), start_anywhere=False, max_distance=9.0, **CALM))
    env.task[:] = torch.tensor([0, 1], device=env.device)
    env._begin_strike(torch.arange(2, device=env.device))
    q = torch.tensor(checks.probe_pose("left_fist", env.sim.bag), dtype=torch.float32, device=env.device)
    env.q[:, :30] = q
    env.qd[:, :29] = 0.0
    env.qd[:, 0] = checks.PROBE_SPEED
    import newton
    newton.eval_fk(env.sim.model, env.sim.s0.joint_q, env.sim.s0.joint_qd, env.sim.s0)
    env.settings.action_scale = 1.0
    bonus = torch.zeros(2, device=env.device)
    for _ in range(4):
        hold = q[7:] - env._reference(1)[0][:, 7:]
        env.step(hold)
        bonus += (env.landed.float())
    assert env.touched.all()
    assert bonus[0] > 0 and bonus[1] == 0
    assert abs(float(env.hit_speed[0]) - checks.PROBE_SPEED) < 0.3


def test_self_clearance_matches_numpy(env):
    env.reset()
    k = ik.body()
    x = env.body_q[:, : len(k.links)].cpu().numpy()
    caps = motion_checks.capsules(ik._quat_matrix(x[..., 3:]), x[..., :3].astype(float))
    want = np.min([motion_checks.segment_distance(*caps[a][:2], *caps[b][:2]) - caps[a][2] - caps[b][2]
                   for a, b in motion_checks.PAIRS], axis=0)
    assert np.allclose(env.self_clearance().cpu().numpy(), want, atol=2e-3)


def test_no_bonus_above_joint_speed_limit():
    """The same hit pays only if no joint went past its speed limit beforehand."""
    env = StrikeEnv(2, EnvConfig(tasks=("jab",), start_anywhere=False, **CALM))
    env.bag_force[:] = 0.0
    env.bag_force[:, env.sim.parts.index("left_fist")] = 100.0
    env.strike_height[env.skill[0]] = env._point_velocity(env.strike_body[env.skill], env.strike_local[env.skill])[0][0, 2]
    env.limb_velocity = env.strike_into[env.skill] * 3.0
    env.top_speed[:] = torch.tensor([0.5, 1.2], device=env.device)
    bonus = env._strike_bonus()
    assert bonus[0] > 0.5 and bonus[1] == 0


def test_swing_reward_needs_the_limb_on_its_path():
    """At the reference pose the swing term is full just before impact, zero outside that window and when far off."""
    env = StrikeEnv(3, EnvConfig(tasks=STRIKES, start_anywhere=False, **CALM))
    import newton
    for i in range(len(STRIKES)):
        env.task[:] = i
        env._begin_strike(torch.arange(3, device=env.device))
        env.frame[:] = env.impact_frame[env.skill] + torch.tensor([-1, 1, -1], device=env.device)
        env.q[:, :30] = env._reference()[0]
        env.q[2, 0] -= 0.5  # standing too far back
        newton.eval_fk(env.sim.model, env.sim.s0.joint_q, env.sim.s0.joint_qd, env.sim.s0)
        swing = env._swing()
        assert swing[0] > 0.99 and swing[1] == 0 and swing[2] < 0.01


@pytest.mark.parametrize("name", COMBOS)
def test_combo_looks_like_each_strike_in_turn(name):
    """The combo's timeline is the four single motions, joined without a jump, then a 3 s hold."""
    env = StrikeEnv(1, EnvConfig(tasks=(name,), start_anywhere=False, **CALM))
    order = [TASKS.index(t) for t in COMBOS[name]]
    assert env.ref.skill[0].unique_consecutive().tolist() == order
    assert int(env.ref.length[0]) == sum(int(env.ref.moving[i]) for i in order) + 150
    q = env.ref.q[env.ref.skill[0], env.ref.local[0]]
    assert (q[1:, 7:] - q[:-1, 7:]).abs().max() < 0.6 and (q[1:, :3] - q[:-1, :3]).abs().max() < 0.05


def test_combo_scores_each_strike_separately():
    """A new strike starts with a clean slate, and the outcome of the previous one is kept."""
    env = StrikeEnv(2, EnvConfig(tasks=("combo_leg",), start_anywhere=False, **CALM))
    first = int(env.ref.moving[TASKS.index("jab")])
    env.frame[:] = first - 1
    env.landed[0] = env.touched[0] = True
    env.hit_speed[0] = 4.0
    env.step(torch.zeros(2, 23, device=env.device))
    assert env.skill.tolist() == [TASKS.index("cross")] * 2 and env.stage.tolist() == [1, 1]
    assert not env.landed.any() and not env.touched.any()
    assert env.record["landed"][:, 0].tolist() == [1, 0] and env.record["hit_speed"][0, 0] == 4.0
