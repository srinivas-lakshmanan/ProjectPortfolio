"""Run the exported scene and policy in Newton, using only the files in this folder.

    python example_newton.py                          # 32 slightly different attempts at the head-kick combo
    python example_newton.py --task combo_leg
    python example_newton.py --view                   # watch one attempt

Needs newton==1.9.0 with its MuJoCo solver, warp-lang and usd-core. It doubles as a template for another engine: `World` is the only
part that talks to the simulator.
"""

import argparse

import numpy as np
import warp as wp

import newton
from controller import HERE, KickboxingController, rotate
from newton.sensors import SensorContact

SCENE = HERE / "scene" / "kickboxing_scene.usda"
DETAILED = HERE / "scene" / "kickboxing_scene_with_visuals.usda"  # optional, see build_export.py


def short(label):
    return label.rsplit("/", 1)[-1]


class World:
    """`n` copies of the USD scene. Nothing is patched after loading: the physics comes from the file."""

    def __init__(self, spec: dict, n: int = 1, visuals: bool = False):
        self.n, c = n, spec["control"]
        self.substeps, self.dt = c["physics_hz"] // c["policy_hz"], 1.0 / c["physics_hz"]
        one = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(one)
        detailed = visuals and DETAILED.exists()
        one.add_usd(str(DETAILED if detailed else SCENE), load_visual_shapes=detailed, hide_collision_shapes=detailed)
        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        scene.gravity = one.gravity
        scene.replicate(one, n)
        self.model = m = scene.finalize()
        self.body = {short(l): i for i, l in enumerate(one.body_label)}
        self.nb = one.body_count
        s = spec["training_solver"]
        self.solver = newton.solvers.SolverMuJoCo(m, iterations=s["iterations"], ls_iterations=s["line_search_iterations"],
                                                  njmax=150, nconmax=40, integrator=s["integrator"],
                                                  cone=s["friction_cone"], impratio=s["impratio"])
        # Joint order in this simulator -> joint order of the policy.
        label = {short(l): j for j, l in enumerate(one.joint_label)}
        order = [label[j["name"]] for j in spec["joints"]]
        self.jq, self.jv = np.array(one.joint_q_start)[order], np.array(one.joint_qd_start)[order]
        root = next(j for j, k in enumerate(one.joint_type) if k == newton.JointType.FREE)
        self.root_q, self.root_v = one.joint_q_start[root], one.joint_qd_start[root]

        names = [short(l) for l in one.shape_label]
        parts = [i for i, l in enumerate(one.shape_label) if "/g1/" in l and "/colliders/" in l]
        self.parts, ns, bag = [names[i] for i in parts], one.shape_count, names.index("bag_collider")
        sensed = [w * ns + i for w in range(n) for i in parts]
        self.sensor = SensorContact(m, sensing_shapes=sensed, counterpart_shapes=[w * ns + bag for w in range(n)],
                                    measure_total=False)
        rows = {x: i for i, x in enumerate(self.sensor.sensing_indices)}
        self.rows = np.array([rows[x] for x in sensed]).reshape(n, -1)
        self.contacts = newton.CollisionPipeline(m, rigid_contact_max=self.solver.get_max_contact_count(),
                                                 soft_contact_max=0).contacts()
        self.observables = self.solver.observables(contacts=self.contacts, kinds=self.sensor.solver_observable_kinds)
        self.s0, self.s1, self.control = m.state(), m.state(), m.control()
        self.com = m.body_com.numpy().reshape(n, self.nb, 3)

    def reset(self, spec, joint_noise=0.0, seed=0):
        q = self.model.joint_q.numpy().reshape(self.n, -1).copy()
        start = spec["initial_state"]
        q[:, self.root_q:self.root_q + 7] = start["pelvis_position"] + start["pelvis_quat_xyzw"]
        q[:, self.jq] = [j["guard_rad"] for j in spec["joints"]]
        q[:, self.jq] += np.random.default_rng(seed).uniform(-joint_noise, joint_noise, (self.n, len(self.jq)))
        self.solver.reset(self.s0)
        self.s0.joint_q.assign(q.flatten())
        self.s0.joint_qd.zero_()
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.force = np.zeros((self.n, len(self.parts)))
        self._read()

    def _read(self):
        self.q, self.v = self.s0.joint_q.numpy().reshape(self.n, -1), self.s0.joint_qd.numpy().reshape(self.n, -1)
        self.x, self.u = self.s0.body_q.numpy().reshape(self.n, self.nb, 7), self.s0.body_qd.numpy().reshape(self.n, self.nb, 6)

    def state(self, w: int) -> dict:
        bag, r, v = self.body["heavy_bag"], self.root_q, self.root_v
        x = self.x[w, bag]
        return {"pelvis_position": self.q[w, r:r + 3], "pelvis_quat_xyzw": self.q[w, r + 3:r + 7],
                "pelvis_com_velocity": self.v[w, v:v + 3], "pelvis_angular_velocity": self.v[w, v + 3:v + 6],
                "joint_position": self.q[w, self.jq], "joint_velocity": self.v[w, self.jv],
                "bag_com_position": x[:3] + rotate(x[3:], self.com[w, bag]), "bag_com_velocity": self.u[w, bag, :3],
                "bag_contact": self.force[w].max() > 0}

    def point(self, w: int, link: str, local):
        """World position and velocity of a point fixed on a link."""
        i = self.body[link]
        x, u = self.x[w, i], self.u[w, i]
        p = x[:3] + rotate(x[3:], np.asarray(local, float))
        return p, u[:3] + np.cross(u[3:], p - x[:3] - rotate(x[3:], self.com[w, i]))

    def step(self, targets):
        """Advance one policy step. `force` becomes the peak contact force between each robot part and the bag [N]."""
        t = self.control.joint_target_q.numpy().reshape(self.n, -1)
        t[:, self.jq] = targets
        self.control.joint_target_q.assign(t.flatten())
        self.force[:] = 0.0
        for _ in range(self.substeps):
            self.solver.step(self.s0, self.s1, self.control, self.contacts, self.dt, observables=self.observables)
            self.sensor.update(self.s0, self.contacts, observables=self.observables)
            f = np.linalg.norm(self.sensor.force_matrix.numpy()[self.rows, 0], axis=-1)
            self.force = np.maximum(self.force, f)
            self.s0, self.s1 = self.s1, self.s0
        self._read()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="combo_head")
    p.add_argument("--trials", type=int, default=32)
    p.add_argument("--noise", type=float, default=0.05, help="random change of each starting joint angle [rad]")
    p.add_argument("--view", action="store_true")
    a = p.parse_args()
    wp.config.quiet = True
    n = 1 if a.view else a.trials
    robots = [KickboxingController(a.task) for _ in range(n)]
    spec, first = robots[0].spec, robots[0]
    world = World(spec, n, visuals=a.view)
    world.reset(spec, a.noise)
    viewer = None
    if a.view:
        viewer = newton.viewer.ViewerGL()
        viewer.set_model(world.model)
        viewer.set_camera(wp.vec3(0.3, -2.4, 1.0), -6.0, 90.0)

    rules, skills = spec["strike_scoring"], spec["skills"]
    speed_limit = np.array([j["speed_limit_rad_s"] for j in spec["joints"]])
    stages = int(first.ref["stage"].max()) + 1
    hit, landed = np.zeros((n, stages), bool), np.zeros((n, stages), bool)
    info, fastest, fallen = np.full((n, stages, 3), np.nan), np.zeros((n, stages)), np.zeros(n, bool)
    names = [skills[first.ref["skill"][np.argmax(first.ref["stage"] == k)]] for k in range(stages)]
    while not first.finished and (viewer is None or viewer.is_running()):
        stage, rule = first.stage, rules["strikes"].get(names[first.stage])
        targets = np.array([c.step(world.state(w)) for w, c in enumerate(robots)])
        before = [world.point(w, rule["link"], rule["point_in_link_m"])[1] for w in range(n)] if rule else None
        world.step(targets)
        for w in range(n):
            up = rotate(world.state(w)["pelvis_quat_xyzw"], np.array([0.0, 0.0, 1.0]))[2]
            fallen[w] |= up < 0.5 or world.q[w, world.root_q + 2] < 0.45
            if rule is None or hit[w, stage]:
                continue
            if world.force[w].max() == 0:
                fastest[w, stage] = max(fastest[w, stage], (np.abs(world.v[w, world.jv]) / speed_limit).max())
                continue
            hit[w, stage] = True
            height = world.point(w, rule["link"], rule["point_in_link_m"])[0][2]
            into = before[w] @ np.array(rule["direction_into_bag"])
            part = world.parts[world.force[w].argmax()]
            landed[w, stage] = (part in rule["first_contact"] and into > rules["min_speed_into_bag_m_s"]
                                and abs(height - rule["height_m"]) < rules["height_tolerance_m"] and fastest[w, stage] <= 1.0)
            info[w, stage] = into, height, world.force[w].max()
        if viewer:
            viewer.begin_frame(first.frame / spec["control"]["policy_hz"])
            viewer.log_state(world.s0)
            viewer.end_frame()
    for k, name in enumerate(names):
        if name in rules["strikes"]:
            v = np.nanmedian(info[:, k], 0) if hit[:, k].any() else [np.nan] * 3
            print(f"{name:15s} landed {landed[:, k].mean():4.0%}   {v[0]:4.1f} m/s into the bag at {v[1]:.2f} m, {v[2]:5.0f} N at first contact")
    print(f"standing at the end {(~fallen).mean():.0%}")
    if names[0] in rules["strikes"]:
        print(f"everything landed and still standing: {(landed.all(1) & ~fallen).mean():.0%} of {n}")


if __name__ == "__main__":
    main()
