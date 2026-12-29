"""Batched simulation of G1 + bag. One `step` is one 50 Hz control step."""

import numpy as np
import torch
import warp as wp

import newton
from g1_combo import robot, stance
from g1_combo.bag import BagConfig, add_bag
from newton.sensors import SensorContact

CONTROL_DT = 0.02
SUBSTEPS = 4  # 200 Hz physics
NJ = 23
# What can differ between worlds, with the value every world has by default. Masses and motor strength are multipliers.
CONDITIONS = {"friction": robot.FRICTION, "robot_mass": 1.0, "bag_mass": 1.0, "motor": 1.0, "bag_x": 0.0, "bag_y": 0.0}


@wp.kernel
def clear_peaks(peak: wp.array2d(dtype=float), impulse: wp.array2d(dtype=float)):
    i, j = wp.tid()
    peak[i, j] = 0.0
    impulse[i, j] = 0.0


@wp.kernel
def gather_forces(force: wp.array2d(dtype=wp.vec3), rows: wp.array2d(dtype=int), dt: float,
                  peak: wp.array2d(dtype=float), impulse: wp.array2d(dtype=float)):
    w, k = wp.tid()
    f = wp.length(force[rows[w, k], 0])
    peak[w, k] = wp.max(peak[w, k], f)
    impulse[w, k] += f * dt


class Sim:
    """`worlds` independent copies of the scene on the GPU.

    After each `step`, `bag_force` [N, peak substep] and `bag_impulse` [N s] have shape
    [worlds, len(self.parts)]: contact between each robot part and the bag during that step.
    """

    def __init__(self, worlds: int = 1, bag: BagConfig = BagConfig(), visuals: bool = False, substeps: int = SUBSTEPS):
        assert substeps % 2 == 0, "state buffers must end each control step where they started"
        self.worlds, self.bag, self.substeps, self.dt = worlds, bag, substeps, CONTROL_DT / substeps
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        self.joint_names = robot.add_robot(b, visuals)
        assert len(self.joint_names) == NJ
        add_bag(b, bag, visuals)
        self.body = {robot.short(l): i for i, l in enumerate(b.body_label)}
        self.nq, self.nd, self.nb, ns = b.joint_coord_count, b.joint_dof_count, b.body_count, b.shape_count
        labels = [robot.short(l) for l in b.shape_label]
        solid = [i for i in range(ns) if b.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)]
        bag_shape = labels.index("bag_collider")
        # The imported feet and torso boxes are all called "Cube"; name them after their link.
        name = {i: labels[i] if labels[i] != "Cube" else robot.short(b.body_label[b.shape_body[i]]) for i in solid}
        parts = [i for i in solid if i != bag_shape]
        self.parts = [name[i] for i in parts]

        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        scene.gravity = robot.GRAVITY
        scene.replicate(b, worlds)
        scene.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=robot.FRICTION))
        self.model = m = scene.finalize()
        assert np.allclose(m.gravity.numpy(), robot.GRAVITY), "every world needs Earth gravity"
        self.solver = newton.solvers.SolverMuJoCo(m, iterations=20, ls_iterations=30, njmax=150, nconmax=40,
                                                  integrator="implicitfast", cone="elliptic", impratio=10.0)

        sensed = [w * ns + i for w in range(worlds) for i in parts]
        self.sensor = SensorContact(m, sensing_shapes=sensed, measure_total=False,
                                    counterpart_shapes=[w * ns + bag_shape for w in range(worlds)])
        row = {s: i for i, s in enumerate(self.sensor.sensing_indices)}
        self._feet = [i for i in solid if name[i].endswith("ankle_roll_link")]
        self._ns, self._defaults = ns, None
        self._rows = wp.array(np.array([row[s] for s in sensed]).reshape(worlds, -1), dtype=int)
        pipeline = newton.CollisionPipeline(m, rigid_contact_max=self.solver.get_max_contact_count(),
                                            soft_contact_max=0)
        self.contacts = pipeline.contacts()
        self.observables = self.solver.observables(contacts=self.contacts, kinds=self.sensor.solver_observable_kinds)
        self.bag_force = wp.zeros((worlds, len(parts)), dtype=float)
        self.bag_impulse = wp.zeros((worlds, len(parts)), dtype=float)

        self.s0, self.s1, self.control = m.state(), m.state(), m.control()
        self.reset()
        with wp.ScopedCapture() as cap:
            self._step()
        self.graph = cap.graph
        self.reset()

    def set_conditions(self, values: dict):
        """Give every world its own physics. `values` maps names from CONDITIONS to tensors [worlds].

        friction: feet on floor. motor: scales torque limits, stiffness and damping together. bag_x, bag_y: shift [m].
        Names left out go back to their default. Call `reset` afterwards: moving the bag's hook does not move the bag.
        """
        m, n = self.model, self.worlds
        assert not set(values) - set(CONDITIONS), "unknown condition"
        v = {k: torch.as_tensor(values.get(k, x), dtype=torch.float32, device=str(m.device)).expand(n)
             for k, x in CONDITIONS.items()}
        views = {k: wp.to_torch(getattr(m, k)) for k in (
            "shape_material_mu", "body_mass", "body_inv_mass", "body_inertia", "body_inv_inertia", "joint_effort_limit",
            "joint_target_ke", "joint_target_kd", "joint_X_p")}
        if self._defaults is None:
            self._defaults = {k: x.clone() for k, x in views.items()}
        base = self._defaults
        # MuJoCo uses the larger friction of the two surfaces, so the floor's own value must not dominate.
        mu = views["shape_material_mu"]
        mu[n * self._ns:] = 0.0
        mu[:n * self._ns].view(n, -1)[:, self._feet] = v["friction"][:, None]
        scale = v["robot_mass"][:, None].repeat(1, self.nb)
        scale[:, self.body["heavy_bag"]] = v["bag_mass"]
        scale = scale.flatten()
        views["body_mass"][:] = base["body_mass"] * scale
        views["body_inv_mass"][:] = base["body_inv_mass"] / scale
        views["body_inertia"][:] = base["body_inertia"] * scale[:, None, None]
        views["body_inv_inertia"][:] = base["body_inv_inertia"] / scale[:, None, None]
        for k in ("joint_effort_limit", "joint_target_ke", "joint_target_kd"):
            views[k].view(n, -1)[:, 6:6 + NJ] = base[k].view(n, -1)[:, 6:6 + NJ] * v["motor"][:, None]
        hook = m.joint_label.index(next(l for l in m.joint_label if l.endswith("bag_pivot")))
        at, was = (x.view(n, -1, 7)[:, hook] for x in (views["joint_X_p"], base["joint_X_p"]))
        at[:, 0], at[:, 1] = was[:, 0] + v["bag_x"], was[:, 1] + v["bag_y"]
        f = newton.ModelFlags
        self.solver.notify_model_changed(f.SHAPE_PROPERTIES | f.BODY_INERTIAL_PROPERTIES | f.JOINT_PROPERTIES
                                         | f.JOINT_DOF_PROPERTIES | f.ACTUATOR_PROPERTIES)

    def _step(self):
        wp.launch(clear_peaks, self.bag_force.shape, [self.bag_force, self.bag_impulse])
        for _ in range(self.substeps):
            self.solver.step(self.s0, self.s1, self.control, self.contacts, self.dt, observables=self.observables)
            self.sensor.update(self.s0, self.contacts, observables=self.observables)
            wp.launch(gather_forces, self.bag_force.shape, [self.sensor.force_matrix, self._rows, self.dt],
                      [self.bag_force, self.bag_impulse])
            self.s0, self.s1 = self.s1, self.s0

    def step(self):
        wp.capture_launch(self.graph)

    def reset(self, robot_q=None, robot_qd=None, bag_q=None):
        """Reset every world. Defaults: guard pose, at rest, bag hanging still.

        robot_q [worlds, 30], robot_qd [worlds, 29] and bag_q [worlds, 4] broadcast from a single row.
        The joint targets are set to hold `robot_q`.
        """
        q = np.zeros((self.worlds, self.nq), np.float32)
        qd = np.zeros((self.worlds, self.nd), np.float32)
        q[:, :30] = stance.guard() if robot_q is None else robot_q
        q[:, 30:34] = (0.0, 0.0, 0.0, 1.0) if bag_q is None else bag_q
        if robot_qd is not None:
            qd[:, :29] = robot_qd
        self.solver.reset(self.s0)  # clears warm starts, but also restores the default pose: keep first
        self.s0.joint_q.assign(q.flatten())
        self.s0.joint_qd.assign(qd.flatten())
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.s1.assign(self.s0)
        self.set_targets(q[:, 7:30])

    def set_targets(self, joints):
        """Joint position targets [worlds, 23] in radians."""
        t = self.control.joint_target_q.numpy().reshape(self.worlds, -1)
        t[:, 7:30] = joints
        self.control.joint_target_q.assign(t.flatten())

    def joint_q(self) -> np.ndarray:
        return self.s0.joint_q.numpy().reshape(self.worlds, self.nq)

    def joint_qd(self) -> np.ndarray:
        return self.s0.joint_qd.numpy().reshape(self.worlds, self.nd)

    def body_q(self, name: str) -> np.ndarray:
        return self.s0.body_q.numpy().reshape(self.worlds, self.nb, 7)[:, self.body[name]]

    def bag_tilt(self) -> np.ndarray:
        """Bag swing angle from vertical [rad], per world."""
        q = self.body_q("heavy_bag")[:, 3:]
        return np.arccos(np.clip(1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0))
