"""The hanging heavy bag. Mesh conversion and physics setup copied from robot_kicking/h1_kick/robot.py.

heavy_bag.usd is a visual mesh only, so its mass, swing joint and collider are added here.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

import newton

BAG_USD = Path(__file__).resolve().parents[1] / "heavy_bag.usd"


@dataclass(frozen=True)
class BagConfig:
    mass: float = 30.0  # kg
    scale: float = 2.2  # the source asset is ~50 cm tall; 2.2x makes it ~1.1 m
    bottom: float = 0.25  # clearance below the bag [m]; low enough for a leg-height kick
    x: float = 0.75  # bag axis position in the robot's start frame [m]
    y: float = 0.0
    damping: float = 15.0  # swing damping [N m s/rad]
    mu: float = 0.6


@lru_cache
def bag_meshes(scale: float):
    """Return ({name: (vertices, triangles)}, size) in metres, Z-up, origin at the swing pivot.

    (x, y, z)_asset -> (z, x, y) is a proper rotation from Y-up to Z-up that also points the
    wall bracket along +X, away from the robot.
    """
    stage = Usd.Stage.Open(str(BAG_USD))
    cache = UsdGeom.XformCache()
    s = scale * UsdGeom.GetStageMetersPerUnit(stage)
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


def swing_inertia(cfg: BagConfig):
    """(inertia about the pivot, pivot-to-centre distance), treating the bag as a solid cylinder."""
    _, s = bag_meshes(cfg.scale)
    length, arm = s["top"] - s["bottom"], -0.5 * (s["top"] + s["bottom"])
    return cfg.mass * ((3 * s["radius"] ** 2 + length**2) / 12.0 + arm**2), arm


def add_bag(b: newton.ModelBuilder, cfg: BagConfig, visuals: bool) -> None:
    meshes, size = bag_meshes(cfg.scale)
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
    shape = newton.ModelBuilder.ShapeConfig(density=0.0, ke=2.0e4, kd=4.0e2, mu=cfg.mu, is_visible=False)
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
