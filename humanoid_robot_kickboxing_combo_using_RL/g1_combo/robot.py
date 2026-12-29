"""The Unitree G1: 23 actuated joints, fingers locked into fists, and colliders on every striking surface.

G1_23dof/g1_minimal.usd is not modified. The finger edits go to an in-memory session layer.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Gf, Usd

import newton
from newton import JointTargetMode

G1_USD = Path(__file__).resolve().parents[1] / "G1_23dof" / "g1_minimal.usd"

# Per joint family: stiffness [N m/rad], damping [N m s/rad], armature [kg m^2].
# The USD stiffness imports as ~5700 N m/rad with no damping, which no real motor can do.
# Ankles below ~150 cannot hold the guard without active balancing.
# Armatures are approximate reflected rotor inertias of the G1's actuator types.
DRIVES = {
    "hip_pitch": (300.0, 6.0, 0.0102),
    "hip_roll": (300.0, 6.0, 0.0251),
    "hip_yaw": (200.0, 4.0, 0.0102),
    "knee": (400.0, 7.0, 0.0251),
    "ankle": (200.0, 4.0, 0.0072),
    "torso": (150.0, 4.0, 0.0102),
    "shoulder": (40.0, 1.5, 0.0036),
    "elbow": (40.0, 1.5, 0.0036),
}
LIMIT_KE, LIMIT_KD = 2.0e4, 2.0e2
FRICTION = 0.8
GRAVITY = (0.0, 0.0, -9.81)

# Fist: how far each finger joint is closed [deg]. Signs are for the left hand; the right is mirrored.
FIST = {"three": -100.0, "five": -100.0, "four": -100.0, "six": -100.0, "zero": 0.0, "one": 40.0, "two": 70.0}

STRIKERS = ("left_fist", "right_fist", "left_shin", "right_shin", "left_instep", "right_instep")


def short(label: str) -> str:
    return label.rsplit("/", 1)[-1]


def _stage_with_fists() -> Usd.Stage:
    """Turn the 14 finger joints into fixed joints at the closed pose (their motors are only 0.7 N m)."""
    stage = Usd.Stage.Open(str(G1_USD))
    stage.SetEditTarget(stage.GetSessionLayer())
    axes = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
    for prim in list(stage.Traverse()):
        parts = prim.GetName().split("_")
        if prim.GetTypeName() != "PhysicsRevoluteJoint" or len(parts) != 3 or parts[1] not in FIST:
            continue
        angle = FIST[parts[1]] * (1.0 if parts[0] == "left" else -1.0)
        turn = Gf.Quatf(Gf.Rotation(axes[prim.GetAttribute("physics:axis").Get()], angle).GetQuat())
        rot = prim.GetAttribute("physics:localRot0")
        rot.Set(rot.Get() * turn)
        prim.SetTypeName("PhysicsFixedJoint")
    return stage


@lru_cache
def joint_speed_limits() -> dict:
    """Joint name -> speed limit [rad/s]. Newton does not import physxJoint:maxJointVelocity."""
    stage = Usd.Stage.Open(str(G1_USD))
    return {p.GetName(): float(np.radians(p.GetAttribute("physxJoint:maxJointVelocity").Get()))
            for p in stage.Traverse() if p.GetTypeName() == "PhysicsRevoluteJoint"}


def _add_colliders(b: newton.ModelBuilder) -> None:
    """Primitive colliders fitted to the link meshes. The USD only has boxes on the feet and torso."""
    body = {short(l): i for i, l in enumerate(b.body_label)}
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6, is_visible=False)
    along_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2)  # capsules default to Z
    for s, m in (("left", 1.0), ("right", -1.0)):
        b.add_shape_sphere(body[f"{s}_elbow_roll_link"], xform=wp.transform((0.195, 0.0, 0.0), wp.quat_identity()),
                           radius=0.045, cfg=cfg, label=f"{s}_fist")
        b.add_shape_capsule(body[f"{s}_elbow_roll_link"], xform=wp.transform((0.045, 0.0, 0.0), along_x),
                            radius=0.032, half_height=0.08, cfg=cfg, label=f"{s}_forearm")
        b.add_shape_capsule(body[f"{s}_knee_link"], xform=wp.transform((0.012, 0.004 * m, -0.15), wp.quat_identity()),
                            radius=0.045, half_height=0.10, cfg=cfg, label=f"{s}_shin")
        b.add_shape_capsule(body[f"{s}_ankle_roll_link"], xform=wp.transform((0.05, 0.0, 0.004), along_x),
                            radius=0.028, half_height=0.055, cfg=cfg, label=f"{s}_instep")
        b.add_shape_capsule(body[f"{s}_hip_yaw_link"], xform=wp.transform((-0.03, 0.0, -0.10), wp.quat_identity()),
                            radius=0.05, half_height=0.06, cfg=cfg, label=f"{s}_thigh")
    b.add_shape_sphere(body["torso_link"], xform=wp.transform((0.0, 0.0, 0.41), wp.quat_identity()), radius=0.09,
                       cfg=cfg, label="head")
    b.add_shape_box(body["pelvis"], xform=wp.transform((0.0, 0.0, -0.07), wp.quat_identity()), hx=0.055, hy=0.065,
                    hz=0.075, cfg=cfg, label="pelvis_box")


def add_robot(b: newton.ModelBuilder, visuals: bool) -> list:
    """Add the G1 to an empty builder. Returns the 23 joint names in dof order."""
    b.default_shape_cfg.mu = FRICTION
    b.add_usd(_stage_with_fists(), floating=True, enable_self_collisions=False, collapse_fixed_joints=True,
              load_visual_shapes=visuals, hide_collision_shapes=visuals)
    b.gravity = GRAVITY  # the USD authors a gravity of zero, which the importer applies to the builder
    speed = joint_speed_limits()
    names = []
    for j, kind in enumerate(b.joint_type):
        if kind != newton.JointType.REVOLUTE:
            continue
        name = short(b.joint_label[j])
        names.append(name)
        d = b.joint_qd_start[j]
        ke, kd, armature = next(v for key, v in DRIVES.items() if key in name)
        b.joint_target_ke[d], b.joint_target_kd[d], b.joint_armature[d] = ke, kd, armature
        b.joint_target_mode[d] = int(JointTargetMode.POSITION)
        b.joint_velocity_limit[d] = speed[name]  # not enforced by the MuJoCo solver; for rewards and checks
        b.joint_limit_ke[d], b.joint_limit_kd[d] = LIMIT_KE, LIMIT_KD
    _add_colliders(b)
    # No robot self-collision, including between the colliders added above.
    solid = [i for i in range(b.shape_count) if b.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)]
    for i, s in enumerate(solid):
        for t in solid[i + 1:]:
            b.add_shape_collision_filter_pair(s, t)
    return names
