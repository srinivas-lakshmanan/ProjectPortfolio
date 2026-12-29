import numpy as np
import pytest
import warp as wp

from g1_combo import checks, robot, stance
from g1_combo.sim import SUBSTEPS, Sim

wp.config.quiet = True


@pytest.fixture(scope="module")
def strikes():
    return {n: checks.check_strikes(n) for n in (SUBSTEPS, 2 * SUBSTEPS)}


@pytest.fixture(scope="module")
def holds():
    return {n: checks.check_hold(n) for n in (SUBSTEPS, 2 * SUBSTEPS)}


def test_model():
    sim = Sim(3)
    assert len(sim.joint_names) == 23
    assert not any(k in n for n in sim.joint_names for k in robot.FIST)
    mass = sim.model.body_mass.numpy().reshape(3, -1)
    assert np.allclose(mass[:, :-1].sum(1), 32.24, atol=0.01)  # locking the fingers loses no mass
    assert np.allclose(sim.model.gravity.numpy(), robot.GRAVITY)  # the USD authors zero gravity
    assert set(robot.STRIKERS) <= set(sim.parts)


def test_guard_feet_flat_and_within_limits():
    kin, q = stance.kinematics(), stance.guard()
    assert ((q[7:] > kin.lower) & (q[7:] < kin.upper)).all()
    x = kin.fk(q)
    for side in ("left", "right"):
        foot = x[kin.body[f"{side}_ankle_roll_link"]]
        assert abs(foot[2] - stance.ANKLE_HEIGHT) < 1e-3
        assert stance.rotate(foot[3:], [0.0, 0.0, 1.0])[2] > 0.9999


def test_guard_holds_10s(holds):
    for h in holds.values():
        assert h["finite"] and h["max_tilt_deg"] < 2.0 and h["drift_m"] < 0.02
        assert h["end_max_joint_speed"] < 0.05 and h["max_torque_fraction"] < 0.8 and h["bag_force_N"] == 0.0


@pytest.mark.parametrize("part", robot.STRIKERS)
def test_striker_registers_and_moves_bag(strikes, part):
    for s in strikes.values():
        assert s[part]["starts_clear"] and s[part]["first_contact"] == part
        assert s[part]["bag_tilt_at_0.4s_deg"] > 1.0
        assert abs(s[part]["impulse_vs_bag_momentum"] - 1.0) < 0.10


@pytest.mark.parametrize("part", robot.STRIKERS)
def test_strike_agrees_at_half_timestep(strikes, part):
    a, b = (s[part] for s in strikes.values())
    for key in ("impulse_Ns", "bag_tilt_at_0.4s_deg"):
        assert abs(a[key] - b[key]) < 0.10 * b[key]


def test_bag_swings_like_a_damped_pendulum():
    b = checks.check_bag(SUBSTEPS)
    assert abs(b["period_s"] - b["expected_period_s"]) < 0.02 * b["expected_period_s"]
    assert abs(b["swing_after_10s_deg"] - b["expected_after_10s_deg"]) < 0.3
    assert b["swing_after_20s_deg"] < 0.5


def test_worlds_are_independent():
    """A strike in world 0 must not disturb the guard in world 1."""
    sim = Sim(2)
    qd = np.zeros((2, 29))
    qd[0, 0] = checks.PROBE_SPEED
    sim.reset(np.array([checks.probe_pose("right_shin", sim.bag), stance.guard()]), qd)
    hit = np.zeros(2)
    for _ in range(50):
        sim.step()
        hit = np.maximum(hit, sim.bag_force.numpy().max(1))
    assert hit[0] > 0 and hit[1] == 0
    assert np.linalg.norm(sim.joint_q()[1, :3] - stance.guard()[:3]) < 0.02
