"""python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h1_kick import evaluate, motion, robot
from h1_kick.sim import CONTROL_DT, Rollout


@pytest.fixture(scope="module")
def z():
    return np.load(evaluate.OUT / "kick.npz")["mean"]


@pytest.fixture(scope="module")
def nominal(z):
    return evaluate.trace(z, 6.0)


def test_scene_matches_usd():
    s = robot.build(1, robot.BagConfig())
    m = s.model
    assert s.joint_names == motion.JOINTS
    assert m.body_mass.numpy()[: s.body["heavy_bag"]].sum() == pytest.approx(51.62, abs=0.01)
    knee = 6 + s.joint_names.index("right_knee")
    assert m.joint_effort_limit.numpy()[knee] == pytest.approx(300)
    assert m.joint_velocity_limit.numpy()[knee] == pytest.approx(14, abs=0.01)
    assert np.degrees(m.joint_limit_upper.numpy()[knee]) == pytest.approx(117.5, abs=0.1)


def test_bag_swings_like_a_pendulum(z):
    log, mt, _ = evaluate.trace(z, 6.0)
    i = int(mt["hit_t"] / CONTROL_DT) + 20
    up = log["bag_up"][i:]
    axis = np.linalg.svd(up[:, :2] - up[:, :2].mean(0), full_matrices=False)[2][0]
    x = up[:, :2] @ axis
    zero = np.where(np.diff(np.sign(x)) != 0)[0]
    period = 2 * np.diff(zero).mean() * CONTROL_DT
    meshes, size = robot._bag_meshes(robot.BagConfig())
    r, length, arm = size["radius"], size["top"] - size["bottom"], -(size["top"] + size["bottom"]) / 2
    expected = 2 * np.pi * np.sqrt(((3 * r * r + length**2) / 12 + arm**2) / (9.81 * arm))
    assert period == pytest.approx(expected, rel=0.03)


def test_free_standing_kick(nominal):
    log, mt, _ = nominal
    assert log["support"].max() == 0.0, "no external force may act on the robot"
    assert evaluate.success({k: np.array([v]) for k, v in mt.items()})[0]
    assert mt["fall_t"] > 1e3 and 6.0 - mt["hit_t"] > 3.0
    assert np.abs(log["tau"]).max() <= 1.0


def test_robust_to_small_errors(z):
    assert evaluate.success(evaluate.trials(z, 128, 6.0, push=0, pos=0.01)).mean() > 0.9


def test_result_survives_finer_timestep(z):
    assert evaluate.success(evaluate.trials(z, 64, 6.0, push=0, pos=0.0, substeps=4)).mean() > 0.9
