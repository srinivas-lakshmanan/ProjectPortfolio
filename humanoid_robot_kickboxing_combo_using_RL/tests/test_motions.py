import numpy as np
import pytest

from g1_combo import ik, motion_checks, motions

NAMES = ["jab", "cross", "switch_kick", "rear_kick_head", "rear_kick_leg"]
ZONES = {"jab": (1.05, 1.20), "cross": (1.05, 1.20), "switch_kick": (0.70, 0.90), "rear_kick_head": (1.10, 1.20),
         "rear_kick_leg": (0.35, 0.50)}


@pytest.fixture(scope="module")
def clips():
    return motions.all_motions()


@pytest.fixture(scope="module")
def results(clips):
    return {n: motion_checks.check(m) for n, m in clips.items()}


@pytest.mark.parametrize("name", NAMES)
def test_strike_lands_with_the_right_limb(results, name):
    r = results[name]
    assert r["first_contact"] == motions_part(name)
    assert ZONES[name][0] <= r["impact_height_m"] <= ZONES[name][1]
    assert r["speed_into_bag_m_s"] > (2.0 if name == "jab" else 3.5)
    assert r["other_parts_to_bag_m"] > 0.03
    assert r["windup_to_bag_m"] > 0.10


def motions_part(name):
    return {"jab": "left_fist", "cross": "right_fist", "switch_kick": "left_shin"}.get(name, "right_shin")


@pytest.mark.parametrize("name", NAMES)
def test_joint_limits_self_collision_and_feet(results, name):
    r = results[name]
    assert r["limit_margin_deg"] > 1.0 and r["max_speed_fraction"] < 0.8
    assert r["self_clearance_m"] > 0.03
    assert r["foot_slip_m"] < 0.005 and r["foot_below_floor_m"] > -0.005


@pytest.mark.parametrize("name", NAMES)
def test_starts_and_ends_in_guard(clips, name):
    for q in (clips[name].q[0], clips[name].q[-1]):
        assert np.abs(q - motions.guard_pose()).max() < 0.03


def test_hop_is_ballistic(clips):
    m, k = clips["switch_kick"], ik.body()
    air = np.flatnonzero(~m.planted.any(1))
    assert 0.1 < len(air) / motions.RATE < 0.3
    rot, pos, *_ = k.fk(m.q)
    z = k.centre_of_mass(rot, pos)[0][air, 2]
    assert np.allclose(np.diff(z, 2) * motions.RATE**2, -9.81, atol=0.1)


@pytest.mark.parametrize("finish", ["head", "leg"])
def test_combo_is_continuous(clips, finish):
    c = motions.combo(clips, finish)
    assert np.abs(np.diff(c["q"], axis=0)).max() < 0.15
    assert list(np.unique(c["strike_index"])) == [0, 1, 2, 3]


def test_segment_distance():
    a = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]])
    assert np.isclose(motion_checks.segment_distance(*a, np.array([[0.5, -1, 1.0]]), np.array([[0.5, 1, 1.0]]))[0], 1)
    assert np.isclose(motion_checks.segment_distance(*a, np.array([[2.0, 0, 0]]), np.array([[3.0, 0, 0]]))[0], 1)
