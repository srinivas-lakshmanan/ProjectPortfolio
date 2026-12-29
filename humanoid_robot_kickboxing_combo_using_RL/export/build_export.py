"""Rebuild everything in this folder from the project. Not needed to use the package.

    .venv\\Scripts\\python export/build_export.py              # run from the project root
    .venv\\Scripts\\python export/build_export.py --visuals    # also the detailed meshes, for your own use

Do not share or commit what --visuals writes: it contains the heavy bag's mesh, whose license does not allow redistribution.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import newton
from g1_combo import motions, policy, robot, stance
from g1_combo.bag import BagConfig, add_bag
from g1_combo.env import COMBOS, TASKS, StrikeEnv, quat_rotate
from g1_combo.sim import CONTROL_DT, NJ, SUBSTEPS, Sim

RUN = "robust"
SCENE, POLICY = HERE / "scene", HERE / "policy"
DEG = float(np.degrees(1.0))
ROBOT, BAG = "/World/g1", "/World/heavy_bag"


def quat(q):
    """xyzw array -> Gf.Quatf."""
    return Gf.Quatf(float(q[3]), *(float(v) for v in q[:3]))


def vec(v):
    return Gf.Vec3f(*(float(x) for x in v))


def place(prim, x):
    g = UsdGeom.Xformable(prim)
    g.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(v) for v in x[:3])))
    g.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(quat(x[3:]))


def extra(prim, **values):
    """Attributes outside the UsdPhysics standard, written in the namespaces Newton and PhysX already use."""
    for name, v in values.items():
        prim.CreateAttribute(name.replace("__", ":"), Sdf.ValueTypeNames.Float).Set(float(v))


# --- scene ---

def write_visuals(path) -> dict:
    """Meshes only, grouped by the link they ride on. Returns {link: prim path}."""
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    robot.add_robot(b, True)
    add_bag(b, BagConfig(), True)
    s = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    s.SetDefaultPrim(s.DefinePrim("/visuals", "Scope"))
    groups = {}
    for i, label in enumerate(b.shape_label):
        kind = b.shape_type[i]
        if b.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES):
            continue
        body = b.shape_body[i]
        link = robot.short(b.body_label[body]) if body >= 0 else "static"
        if link not in groups:
            groups[link] = f"/visuals/{link}"
            UsdGeom.Xform.Define(s, groups[link])
        name = label.split("/")[2] if label.startswith("/g1/") else label
        at = f"{groups[link]}/{name}"
        if kind == newton.GeoType.BOX:
            g = UsdGeom.Cube.Define(s, at)
            g.CreateSizeAttr(2.0)
            place(g.GetPrim(), np.array(b.shape_transform[i]))
            UsdGeom.Xformable(g).AddScaleOp().Set(vec(b.shape_scale[i]))
        else:
            mesh = b.shape_source[i]
            v, t = np.array(mesh.vertices, np.float32) * np.array(b.shape_scale[i], np.float32), np.array(mesh.indices, np.int32)
            # The source stores every triangle with its own corners: merge the duplicates.
            v, back = np.unique(v, axis=0, return_inverse=True)
            t = back.reshape(-1)[t].astype(np.int32)
            g = UsdGeom.Mesh.Define(s, at)
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(t))
            g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t) // 3, 3, np.int32)))
            g.CreateSubdivisionSchemeAttr("none")
            g.CreateExtentAttr([vec(v.min(0)), vec(v.max(0))])
            place(g.GetPrim(), np.array(b.shape_transform[i]))
        g.CreateDisplayColorAttr([vec(b.shape_color[i])])
    s.GetRootLayer().Save()
    return groups


def material(s, name, mu, ke, kd):
    m = UsdShade.Material.Define(s, f"/World/PhysicsMaterials/{name}")
    p = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    p.CreateStaticFrictionAttr(mu)
    p.CreateDynamicFrictionAttr(mu)
    p.CreateRestitutionAttr(0.0)
    extra(m.GetPrim(), newton__contactStiffness=ke, newton__contactDamping=kd)
    # The training simulator uses the larger of the two friction values.
    m.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")
    return m


def write_scene(sim: Sim) -> dict:
    """Write the physics exactly as the training simulator holds it, and return the same numbers in SI units."""
    m = sim.model
    a = {k: getattr(m, k).numpy() for k in (
        "body_mass", "body_com", "body_inertia", "joint_type", "joint_parent", "joint_child", "joint_X_p", "joint_X_c",
        "joint_axis", "joint_qd_start", "joint_limit_lower", "joint_limit_upper", "joint_effort_limit",
        "joint_velocity_limit", "joint_armature", "joint_target_ke", "joint_target_kd", "joint_limit_ke", "joint_limit_kd",
        "shape_body", "shape_type", "shape_scale", "shape_transform", "shape_material_mu", "shape_material_ke",
        "shape_material_kd")}
    links = [robot.short(l) for l in m.body_label]
    pose = sim.s0.body_q.numpy()
    guard = stance.guard()

    s = Usd.Stage.CreateNew(str(SCENE / "kickboxing_scene.usda"))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
    s.SetDefaultPrim(UsdGeom.Xform.Define(s, "/World").GetPrim())
    scene = UsdPhysics.Scene.Define(s, "/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Xform.Define(s, ROBOT)
    path = {l: BAG if l == "heavy_bag" else f"{ROBOT}/{l}" for l in links}

    for i, l in enumerate(links):
        x = UsdGeom.Xform.Define(s, path[l])
        place(x.GetPrim(), pose[i])
        UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(x.GetPrim())
        w, r = np.linalg.eigh(a["body_inertia"][i].reshape(3, 3).astype(float))
        r[:, 2] *= np.sign(np.linalg.det(r))
        mass.CreateMassAttr(float(a["body_mass"][i]))
        mass.CreateCenterOfMassAttr(vec(a["body_com"][i]))
        mass.CreateDiagonalInertiaAttr(vec(w))
        mass.CreatePrincipalAxesAttr(quat(np.array(wp.quat_from_matrix(wp.mat33(r.astype(np.float32))))))
    root = s.GetPrimAtPath(path["pelvis"])
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    root.CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)

    UsdGeom.Scope.Define(s, "/World/joints")
    joints = []
    for j, kind in enumerate(a["joint_type"]):
        if kind == newton.JointType.FREE:
            continue
        name, d = robot.short(m.joint_label[j]), a["joint_qd_start"][j]
        at = f"/World/joints/{name}"
        ball = kind == newton.JointType.BALL
        u = (UsdPhysics.SphericalJoint if ball else UsdPhysics.RevoluteJoint).Define(s, at)
        parent, child = a["joint_parent"][j], a["joint_child"][j]
        if parent >= 0:
            u.CreateBody0Rel().SetTargets([path[links[parent]]])
        u.CreateBody1Rel().SetTargets([path[links[child]]])
        xp, xc = a["joint_X_p"][j], a["joint_X_c"][j]
        u.CreateLocalPos0Attr(vec(xp[:3]))
        u.CreateLocalRot0Attr(quat(xp[3:]))
        u.CreateLocalPos1Attr(vec(xc[:3]))
        u.CreateLocalRot1Attr(quat(xc[3:]))
        if ball:
            u.CreateAxisAttr("Z")
            extra(u.GetPrim(), newton__damping=BagConfig().damping / DEG, newton__armature=0.0)
            continue
        axis = np.round(a["joint_axis"][d], 6)
        assert sorted(axis) == [0, 0, 1], f"{name} must turn about a positive X, Y or Z axis"
        q = float(guard[7 + len(joints)])
        u.CreateAxisAttr("XYZ"[int(axis.argmax())])
        u.CreateLowerLimitAttr(float(a["joint_limit_lower"][d]) * DEG)
        u.CreateUpperLimitAttr(float(a["joint_limit_upper"][d]) * DEG)
        drive = UsdPhysics.DriveAPI.Apply(u.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        # UsdPhysics angles are degrees, so gains are per degree.
        drive.CreateStiffnessAttr(float(a["joint_target_ke"][d]) / DEG)
        drive.CreateDampingAttr(float(a["joint_target_kd"][d]) / DEG)
        drive.CreateMaxForceAttr(float(a["joint_effort_limit"][d]))
        drive.CreateTargetPositionAttr(q * DEG)
        extra(u.GetPrim(), state__angular__physics__position=q * DEG, state__angular__physics__velocity=0.0,
              physxJoint__armature=a["joint_armature"][d], newton__armature=a["joint_armature"][d],
              physxJoint__maxJointVelocity=a["joint_velocity_limit"][d] * DEG,
              newton__limitStiffness=a["joint_limit_ke"][d] / DEG, newton__limitDamping=a["joint_limit_kd"][d] / DEG)
        joints.append({"name": name, "parent": links[parent], "child": links[child],
                       "lower_rad": float(a["joint_limit_lower"][d]), "upper_rad": float(a["joint_limit_upper"][d]),
                       "stiffness_Nm_per_rad": float(a["joint_target_ke"][d]),
                       "damping_Nms_per_rad": float(a["joint_target_kd"][d]),
                       "max_torque_Nm": float(a["joint_effort_limit"][d]),
                       "armature_kgm2": float(a["joint_armature"][d]),
                       "speed_limit_rad_s": float(a["joint_velocity_limit"][d]), "guard_rad": q})
    assert [j["name"] for j in joints] == sim.joint_names

    mats, shapes = {}, []
    groups_ = {n: UsdPhysics.CollisionGroup.Define(s, f"/World/CollisionGroups/{n}") for n in ("robot", "bag", "ground")}
    groups_["robot"].CreateFilteredGroupsRel().SetTargets([groups_["robot"].GetPath()])  # no self-collision
    part = iter(sim.parts)
    for i, label in enumerate(m.shape_label):
        kind, body, scale, x = a["shape_type"][i], a["shape_body"][i], a["shape_scale"][i], a["shape_transform"][i]
        group = "ground" if body < 0 else "bag" if links[body] == "heavy_bag" else "robot"
        name = next(part) if group == "robot" else robot.short(label)
        name = {"left_ankle_roll_link": "left_sole", "right_ankle_roll_link": "right_sole", "torso_link": "chest"}.get(name, name)
        at = f"/World/{name}" if body < 0 else f"{path[links[body]]}/colliders/{name}"
        if body >= 0:
            UsdGeom.Scope.Define(s, f"{path[links[body]]}/colliders")
        info = {"name": name, "link": links[body] if body >= 0 else None}
        if kind == newton.GeoType.SPHERE:
            g = UsdGeom.Sphere.Define(s, at)
            g.CreateRadiusAttr(float(scale[0]))
            info |= {"type": "sphere", "radius_m": float(scale[0])}
        elif kind == newton.GeoType.CAPSULE:
            g = UsdGeom.Capsule.Define(s, at)
            g.CreateAxisAttr("Z")
            g.CreateRadiusAttr(float(scale[0]))
            g.CreateHeightAttr(2 * float(scale[1]))
            info |= {"type": "capsule along local z", "radius_m": float(scale[0]), "cylinder_length_m": 2 * float(scale[1])}
        elif kind == newton.GeoType.PLANE:
            g = UsdGeom.Plane.Define(s, at)
            g.CreateAxisAttr("Z")
            g.CreateWidthAttr(20.0)
            g.CreateLengthAttr(20.0)
            info |= {"type": "infinite plane z=0"}
        else:  # boxes; the feet and chest are unit-cube meshes in the source, which is the same solid
            half = scale if kind == newton.GeoType.BOX else scale / 2
            g = UsdGeom.Cube.Define(s, at)
            g.CreateSizeAttr(1.0)
            info |= {"type": "box", "size_m": [float(2 * h) for h in half]}
        place(g.GetPrim(), x)
        if info["type"] == "box":
            UsdGeom.Xformable(g).AddScaleOp().Set(vec(info["size_m"]))
        g.CreateDisplayColorAttr([Gf.Vec3f(*{"bag": (0.55, 0.06, 0.05), "ground": (0.3, 0.3, 0.32)}.get(group, (0.8, 0.8, 0.82)))])
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        key = tuple(round(float(a[f"shape_material_{k}"][i]), 4) for k in ("mu", "ke", "kd"))
        mat = "bag" if group == "bag" else "ground_and_soles" if key[0] == round(robot.FRICTION, 4) else "robot"
        if mat not in mats:
            mats[mat] = (material(s, mat, *key), key)
        assert mats[mat][1] == key
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[mat][0], materialPurpose="physics")
        groups_[group].GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(at)
        shapes.append(info | {"position_m": [float(v) for v in x[:3]], "quat_xyzw": [float(v) for v in x[3:]], "friction": key[0],
                              "contact_stiffness": key[1], "contact_damping": key[2]})
    s.GetRootLayer().Save()
    bodies = [{"name": l, "mass_kg": float(a["body_mass"][i]), "com_m": a["body_com"][i].tolist(),
               "inertia_about_com_kgm2": a["body_inertia"][i].reshape(3, 3).tolist()} for i, l in enumerate(links)]
    return {"bodies": bodies, "joints": joints, "colliders": shapes}


def write_scene_with_visuals():
    """The same scene with the render meshes laid over it and the colliders hidden."""
    groups = write_visuals(SCENE / "visuals.usdc")
    s = Usd.Stage.CreateNew(str(SCENE / "kickboxing_scene_with_visuals.usda"))
    s.GetRootLayer().subLayerPaths.append("./kickboxing_scene.usda")
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
    s.SetDefaultPrim(s.GetPrimAtPath("/World"))
    for link, at in groups.items():
        body = "/World/static" if link == "static" else BAG if link == "heavy_bag" else f"{ROBOT}/{link}"
        s.DefinePrim(f"{body}_visuals" if link == "static" else f"{body}/visuals").GetReferences().AddReference("./visuals.usdc", at)
        colliders = s.GetPrimAtPath(f"{body}/colliders")
        if colliders:
            UsdGeom.Imageable(colliders).CreatePurposeAttr("guide")
    s.GetRootLayer().Save()


# --- policy ---

def write_policy(env):
    c = torch.load(policy.latest(RUN), map_location="cpu", weights_only=True)["actor_state_dict"]
    runner = policy.load(env, policy.latest(RUN))
    layers = sorted({int(k.split(".")[1]) for k in c if k.startswith("mlp.")})

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", c["obs_normalizer._mean"])
            self.register_buffer("scale", 1.0 / (c["obs_normalizer._std"] + 1e-2))  # rsl_rl's epsilon
            mlp = []
            for i in layers:
                w = c[f"mlp.{i}.weight"]
                mlp += [torch.nn.Linear(w.shape[1], w.shape[0]), torch.nn.ELU()]
                mlp[-2].weight.data, mlp[-2].bias.data = w.clone(), c[f"mlp.{i}.bias"].clone()
            self.mlp = torch.nn.Sequential(*mlp[:-1])

        def forward(self, observation):
            return self.mlp((observation - self.mean) * self.scale)

    actor = Actor().eval()
    obs = env.obs
    gap = (actor(obs["policy"].cpu()) - runner(obs).cpu()).abs().max()
    assert gap < 1e-4, f"exported network differs from the trained one by {gap}"
    n = actor.mean.shape[1]
    torch.onnx.export(actor, (torch.zeros(1, n),), str(POLICY / "policy.onnx"), input_names=["observation"],
                      output_names=["action"], dynamic_shapes={"observation": {0: torch.export.Dim("batch")}},
                      dynamo=True, external_data=False, verbose=False)
    # The exporter records source file paths of this computer as debug information: drop them.
    net = onnx.load(str(POLICY / "policy.onnx"))
    for item in (net, net.graph, *net.graph.node, *net.graph.value_info, *net.graph.input, *net.graph.output, *net.graph.initializer):
        item.ClearField("metadata_props")
        item.ClearField("doc_string")
    onnx.checker.check_model(net)
    onnx.save(net, str(POLICY / "policy.onnx"))
    arrays = {"obs_mean": actor.mean.numpy()[0], "obs_scale": actor.scale.numpy()[0]}
    for k, i in enumerate(layers):
        arrays |= {f"weight_{k}": c[f"mlp.{i}.weight"].numpy(), f"bias_{k}": c[f"mlp.{i}.bias"].numpy()}
    np.savez(POLICY / "policy_weights.npz", **arrays)
    return runner, n


def write_references(env):
    """Each task as one 50 Hz timeline: everything the controller looks up, already in simulator conventions."""
    r = env.ref
    for i, task in enumerate(env.settings.tasks):
        n = int(r.length[i]) + 1
        skill, local = r.skill[i, :n], r.local[i, :n]
        progress = (local / r.moving[skill].clamp(min=1)).clamp(max=1.0) * env.is_strike[skill]
        np.savez_compressed(POLICY / "references" / f"{task}.npz", q=r.q[skill, local].cpu().numpy(),
                            joint_velocity=r.qd[skill, local][:, 6:].cpu().numpy(), skill=skill.cpu().numpy(),
                            stage=r.stage[i, :n].cpu().numpy(), progress=progress.cpu().numpy().astype(np.float32))


def write_test_vectors():
    """One undisturbed head-kick combo from the training environment: what went in and what came out, every step."""
    env = StrikeEnv(1, policy.saved_env_config(RUN, tasks=("combo_head",), push_speed=0.0, start_anywhere=False, vary={},
                                               joint_noise=0.0, tilt_noise=0.0))
    act = policy.load(env, policy.latest(RUN))
    rows, contact = [], False
    for _ in range(int(env.ref.length[0])):
        bag, bv = env.body_q[0, env.bag], env.body_qd[0, env.bag]
        com = bag[:3] + quat_rotate(bag[3:], env.body_com[0, env.bag])
        row = {"pelvis_position": env.q[0, :3], "pelvis_quat_xyzw": env.q[0, 3:7], "pelvis_com_velocity": env.qd[0, :3],
               "pelvis_angular_velocity": env.qd[0, 3:6], "joint_position": env.q[0, 7:30], "joint_velocity": env.qd[0, 6:29],
               "bag_com_position": com, "bag_com_velocity": bv[:3], "bag_contact": torch.tensor(contact),
               "observation": env.obs["policy"][0]}
        row = {k: v.detach().cpu().numpy().copy() for k, v in row.items()}
        action = act(env.obs)
        env.step(action)
        # The last step ends the episode and restarts it, after which the target is no longer readable.
        row |= {"action": action[0].cpu().numpy().copy(), "joint_target": env.target[0, 7:30].cpu().numpy().copy()}
        rows.append(row)
        contact = bool((env.bag_force[0] > 0).any())
    np.savez_compressed(POLICY / "test_vectors_combo_head.npz", **{k: np.stack([r[k] for r in rows[:-1]]) for k in rows[0]})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--visuals", action="store_true")
    a = p.parse_args()
    for d in (SCENE, POLICY / "references"):
        d.mkdir(parents=True, exist_ok=True)
    wp.config.quiet = True
    physics = write_scene(Sim(1))
    if a.visuals:
        write_scene_with_visuals()
    env = StrikeEnv(1, policy.saved_env_config(RUN, tasks=(*TASKS, *COMBOS), push_speed=0.0, start_anywhere=False, vary={}))
    _, n = write_policy(env)
    write_references(env)
    write_test_vectors()
    strikes = {}
    for t, m in motions.all_motions().items():
        side, kick = m.part.split("_")[0], "shin" in m.part
        strikes[t] = {"first_contact": [f"{side}_shin", f"{side}_instep"] if kick else [f"{side}_fist"],
                      "link": m.strike.link, "point_in_link_m": list(m.strike.local), "height_m": m.strike.height,
                      "direction_into_bag": motions.strike_target(m.strike)[1].tolist()}
    (HERE / "spec.json").write_text(json.dumps({
        "conventions": "SI units, radians, Z up, quaternions xyzw. The robot starts at the origin and the bag hangs on +X.",
        "control": {"policy_hz": round(1 / CONTROL_DT), "physics_hz": round(SUBSTEPS / CONTROL_DT), "action_size": NJ,
                    "action_clip": 6.0, "action_scale_rad": env.settings.action_scale, "observation_size": n,
                    "observation_clip": 20.0},
        "skills": list(TASKS), "tasks": [*TASKS, *COMBOS],
        "initial_state": {"pelvis_position": stance.guard()[:3].tolist(), "pelvis_quat_xyzw": stance.guard()[3:7].tolist(),
                          "joint_positions": "guard_rad of each joint", "velocities": 0},
        "strike_scoring": {"height_tolerance_m": 0.10, "min_speed_into_bag_m_s": 1.0, "strikes": strikes},
        "bag": {"swing_damping_Nms_per_rad": BagConfig().damping, "mass_kg": BagConfig().mass},
        "training_solver": {"name": "MuJoCo (mujoco_warp) through Newton", "integrator": "implicitfast", "friction_cone": "elliptic",
                            "impratio": 10.0, "iterations": 20, "line_search_iterations": 30,
                            "friction_combine": "max of the two materials"},
        **physics}, indent=1))
    print("wrote", HERE)


if __name__ == "__main__":
    main()
