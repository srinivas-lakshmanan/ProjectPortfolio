"""Scene construction: the H1 robot, the ground, and a hanging heavy bag.

Neither source USD file is modified. Everything they lack (joint armature, a shin
collider, bag physics) is added here in code.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

import newton
from newton import JointTargetMode

ROOT = Path(__file__).resolve().parents[1]
H1_USD = ROOT / "H1" / "h1.usd"
BAG_USD = ROOT / "heavy_bag.usd"

# PD gains per joint family [N m/rad, N m s/rad]. The USD authors 100/10 everywhere,
# which is too soft for the legs to carry the robot on one foot.
GAINS = {
    "hip_yaw": (200.0, 5.0),
    "hip_roll": (300.0, 8.0),
    "hip_pitch": (300.0, 8.0),
    "knee": (300.0, 8.0),
    "ankle": (60.0, 3.0),
    "torso": (300.0, 8.0),
    "shoulder": (100.0, 3.0),
    "elbow": (60.0, 2.0),
}
# Reflected rotor inertia. Not in the USD; same value as the MuJoCo Menagerie H1.
ARMATURE = 0.1
FRICTION = 0.8
# Joint stops. The default is soft enough for the hip to overshoot by 12 degrees on impact.
LIMIT_KE, LIMIT_KD = 2.0e4, 2.0e2


@dataclass
class BagConfig:
    mass: float = 30.0  # kg
    scale: float = 2.2  # the source asset is ~50 cm tall; 2.2x makes it ~1.1 m
    bottom: float = 0.4  # clearance below the bag [m]
    x: float = 0.75  # bag axis position in the robot's start frame [m]
    y: float = 0.10
    damping: float = 3.0  # swing damping [N m s/rad]


@dataclass
class Scene:
    model: newton.Model
    worlds: int
    joint_names: list  # 19 actuated joints, in dof order
    body: dict  # body name -> index within one world
    nq: int  # per-world coordinate count
    nd: int
    nb: int
    bag: BagConfig | None


def _short(label: str) -> str:
    return label.rsplit("/", 1)[-1]


def _bag_meshes(cfg: BagConfig):
    """Yield (name, vertices, triangles) in metres, Z-up, origin at the swing pivot.

    (x, y, z)_asset -> (z, x, y) is a proper rotation from Y-up to Z-up that also points the
    wall bracket along +X, away from the robot.
    """
    stage = Usd.Stage.Open(str(BAG_USD))
    cache = UsdGeom.XformCache()
    s = cfg.scale * UsdGeom.GetStageMetersPerUnit(stage)
    raw = {}
    for name in ("bag", "strips", "chain", "stand"):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/low/{name}"))
        m = np.array(cache.GetLocalToWorldTransform(mesh.GetPrim()))
        p = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        p = (np.c_[p, np.ones(len(p))] @ m)[:, :3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        tris, k = [], 0
        for c in counts:
            tris += [(idx[k], idx[k + j], idx[k + j + 1]) for j in range(1, c - 1)]
            k += c
        raw[name] = (p[:, [2, 0, 1]] * s, np.array(tris, dtype=np.int32))
    bag = raw["bag"][0]
    pivot = np.array([0.0, 0.0, raw["chain"][0][:, 2].max()])
    size = {
        "radius": float(bag[:, 0].max()),
        "top": float(bag[:, 2].max() - pivot[2]),
        "bottom": float(bag[:, 2].min() - pivot[2]),
    }
    return {k: (v - pivot, t) for k, (v, t) in raw.items()}, size


def _add_bag(b: newton.ModelBuilder, cfg: BagConfig, visuals: bool):
    meshes, size = _bag_meshes(cfg)
    r, top, bot = size["radius"], size["top"], size["bottom"]
    length = top - bot
    com = wp.vec3(0.0, 0.0, 0.5 * (top + bot))
    ixx = cfg.mass * (3 * r * r + length * length) / 12.0
    izz = 0.5 * cfg.mass * r * r
    pivot = wp.transform((cfg.x, cfg.y, cfg.bottom - bot), wp.quat_identity())
    body = b.add_link(
        xform=pivot, mass=cfg.mass, com=com, inertia=wp.mat33(ixx, 0, 0, 0, ixx, 0, 0, 0, izz), lock_inertia=True,
        label="heavy_bag",
    )
    joint = b.add_joint_ball(-1, body, parent_xform=pivot, damping=cfg.damping, armature=0.0, label="bag_pivot")
    b.add_articulation([joint], label="bag")
    # A stuffed bag yields: softer contact than foot-on-floor.
    shape = newton.ModelBuilder.ShapeConfig(density=0.0, ke=2.0e4, kd=4.0e2, mu=0.6, is_visible=False)
    b.add_shape_capsule(body, xform=wp.transform(com, wp.quat_identity()), radius=r, half_height=length / 2 - r,
                        cfg=shape, label="bag_collider")
    if visuals:
        look = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        colors = {"bag": (0.55, 0.06, 0.05), "strips": (0.08, 0.08, 0.08), "chain": (0.6, 0.6, 0.62),
                  "stand": (0.15, 0.15, 0.17)}
        for name, (v, t) in meshes.items():
            fixed = name == "stand"
            b.add_shape_mesh(-1 if fixed else body, xform=pivot if fixed else None, cfg=look, color=colors[name],
                             mesh=newton.Mesh(v.astype(np.float32), t.flatten(), compute_inertia=False), label=name)
        wall_x = cfg.x + meshes["stand"][0][:, 0].max() + 0.05
        b.add_shape_box(-1, xform=wp.transform((wall_x, cfg.y, 1.3), wp.quat_identity()), hx=0.05, hy=1.5, hz=1.3,
                        cfg=look, color=(0.62, 0.64, 0.66), label="wall")


def build(worlds: int = 1, bag: BagConfig | None = None, visuals: bool = False) -> Scene:
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.default_shape_cfg.mu = FRICTION
    b.add_usd(str(H1_USD), floating=True, enable_self_collisions=False, collapse_fixed_joints=True,
              load_visual_shapes=visuals, hide_collision_shapes=visuals)

    # Newton does not import physxJoint:maxJointVelocity, so read the speed limits directly.
    stage = Usd.Stage.Open(str(H1_USD))
    speed = {p.GetName(): np.radians(p.GetAttribute("physxJoint:maxJointVelocity").Get())
             for p in stage.Traverse() if p.GetTypeName() == "PhysicsRevoluteJoint"}
    names = []
    for j, jt in enumerate(b.joint_type):
        if jt != newton.JointType.REVOLUTE:
            continue
        name = _short(b.joint_label[j])
        names.append(name)
        d = b.joint_qd_start[j]
        kp, kd = next(g for key, g in GAINS.items() if key in name)
        b.joint_target_ke[d], b.joint_target_kd[d] = kp, kd
        b.joint_target_mode[d] = int(JointTargetMode.POSITION)
        b.joint_armature[d] = ARMATURE
        # Not enforced by the MuJoCo solver; the optimizer penalizes and evaluate.py checks it.
        b.joint_velocity_limit[d] = float(speed[name])
        b.joint_limit_ke[d], b.joint_limit_kd[d] = LIMIT_KE, LIMIT_KD

    # The shin is the striking surface of a roundhouse but has no collider in the USD.
    shin = next(i for i, l in enumerate(b.body_label) if _short(l) == "right_knee_link")
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6, is_visible=False)
    b.add_shape_capsule(shin, xform=wp.transform((0.0, 0.0, -0.21), wp.quat_identity()), radius=0.05,
                        half_height=0.13, cfg=cfg, label="right_shin_collider")
    if bag is not None:
        _add_bag(b, bag, visuals)

    scene = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
    scene.replicate(b, worlds)
    ground = newton.ModelBuilder.ShapeConfig(mu=FRICTION)
    scene.add_ground_plane(cfg=ground)
    model = scene.finalize()
    return Scene(model, worlds, names, {_short(l): i for i, l in enumerate(b.body_label)}, b.joint_coord_count,
                 b.joint_dof_count, b.body_count, bag)


def make_solver(scene: Scene) -> newton.solvers.SolverMuJoCo:
    return newton.solvers.SolverMuJoCo(scene.model, iterations=20, ls_iterations=50, njmax=120, nconmax=30,
                                       integrator="implicitfast", cone="elliptic", impratio=10.0)
