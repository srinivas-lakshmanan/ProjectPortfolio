import numpy as np

from g1_combo import ik, stance


def random_poses(n, seed=0):
    k, rng = ik.body(), np.random.default_rng(seed)
    q = np.zeros((n, 29))
    q[:, :3] = rng.uniform(-0.5, 0.8, (n, 3))
    q[:, 3:6] = rng.uniform(-1.2, 1.2, (n, 3))
    q[:, 6:] = rng.uniform(k.lower[6:], k.upper[6:], (n, 23))
    return q


def test_fk_matches_newton():
    k, kin, q = ik.body(), stance.kinematics(), random_poses(20)
    rot, pos, *_ = k.fk(q)
    for i, s in enumerate(k.to_sim(q)):
        x = kin.fk(s)
        assert np.allclose(x[:, :3], pos[i], atol=2e-5)
        assert np.allclose(ik._quat_matrix(x[:, 3:]), rot[i], atol=2e-5)


def test_ik_reaches_consistent_targets():
    """Targets taken from a real pose must be reachable from a perturbed start."""
    k, q = ik.body(), random_poses(10, 1) * 0.3
    for side in ("left", "right"):  # the solver keeps knees from bending backwards
        q[:, k.dof[f"{side}_knee"]] = np.abs(q[:, k.dof[f"{side}_knee"]]) + 0.15
    rot, pos, *_ = k.fk(q)
    com = k.centre_of_mass(rot, pos)[0]
    g = ik.Goals(q + np.random.default_rng(2).normal(0, 0.1, q.shape), 1e-5)
    for link in ("left_ankle_roll_link", "right_ankle_roll_link", "right_elbow_roll_link"):
        i = k.link[link]
        g.point(link, (0.1, 0, 0), pos[:, i] + rot[:, i] @ (0.1, 0, 0), 1.0)
        g.direction(link, (0, 0, 1), rot[:, i, :, 2], 0.1)
    g.com_xy(com[:, :2], 1.0)
    r2, p2, *_ = k.fk(ik.solve(g))
    assert np.abs(k.centre_of_mass(r2, p2)[0][:, :2] - com[:, :2]).max() < 1e-3
    for link in ("left_ankle_roll_link", "right_ankle_roll_link", "right_elbow_roll_link"):
        i = k.link[link]
        assert np.abs((p2[:, i] + r2[:, i] @ (0.1, 0, 0)) - (pos[:, i] + rot[:, i] @ (0.1, 0, 0))).max() < 1e-3
