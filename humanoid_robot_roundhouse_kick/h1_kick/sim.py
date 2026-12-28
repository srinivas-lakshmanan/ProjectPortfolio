"""Batched rollout: every world tracks its own motion with its own feedback gains.

The controller runs at 100 Hz on the GPU. Joint targets are the motion reference plus a
linear balance correction computed from torso tilt and centre-of-mass offset over the
support foot. Nothing but joint motors acts on the robot unless `assist` > 0.
"""

import numpy as np
import warp as wp

import newton
from h1_kick import robot

DT = 0.005
SUBSTEPS = 2
CONTROL_DT = DT * SUBSTEPS

# Joints the balance feedback may adjust, and which feedback axis drives them.
LATERAL = ["left_hip_roll", "right_hip_roll"]
SAGITTAL = ["left_hip_pitch", "left_ankle", "right_hip_pitch", "right_ankle"]
N_FB = len(LATERAL) + len(SAGITTAL)
N_IN = 4  # tilt, tilt rate, CoM offset, CoM velocity
PHASES = 4  # before kick, single support to impact, impact to landing, after landing


@wp.struct
class Ids:
    nq: int
    nd: int
    nb: int
    pelvis: int
    torso: int
    l_knee: int
    r_knee: int
    l_foot: int
    r_foot: int
    l_elbow: int
    r_elbow: int
    bag: int
    n_robot: int
    bag_radius: float
    bag_top: float
    bag_bottom: float


@wp.struct
class Metrics:
    fall_t: wp.array(dtype=float)
    hit_t: wp.array(dtype=float)
    hit_vel: wp.array(dtype=wp.vec3)  # limb velocity just before contact
    hit_pos: wp.array(dtype=wp.vec3)
    hit_sweep: wp.array(dtype=float)  # right-to-left speed across the line to the bag
    min_gap: wp.array(dtype=float)
    swing: wp.array(dtype=float)  # largest bag tilt [rad]
    foot_peak: wp.array(dtype=float)
    hop: wp.array(dtype=float)  # highest the support foot leaves the floor
    legs_gap: wp.array(dtype=float)
    body_gap: wp.array(dtype=float)  # anything but the kicking leg vs. bag
    effort: wp.array(dtype=float)
    end_vel: wp.array(dtype=float)
    end_tilt: wp.array(dtype=float)
    end_feet: wp.array(dtype=float)
    end_n: wp.array(dtype=float)
    yaw_max: wp.array(dtype=float)
    over_speed: wp.array(dtype=float)  # worst joint speed / limit
    over_range: wp.array(dtype=float)  # worst travel past a joint stop [rad]


@wp.func
def seg_dist(p: wp.vec3, a: wp.vec3, b: wp.vec3) -> float:
    ab = b - a
    t = wp.clamp(wp.dot(p - a, ab) / wp.dot(ab, ab), 0.0, 1.0)
    return wp.length(p - (a + ab * t))


@wp.func
def leg_dist(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3) -> float:
    d = float(1.0e3)
    for i in range(5):
        d = wp.min(d, seg_dist(a0 + (a1 - a0) * (float(i) / 4.0), b0, b1))
    return d


@wp.func
def slope(k: wp.array3d(dtype=float), t: wp.array2d(dtype=float), w: int, i: int, j: int) -> float:
    """Monotone (Fritsch-Butland) tangent: no overshoot between keyframes."""
    if i == 0 or i == 7:
        return 0.0
    a = (k[w, i, j] - k[w, i - 1, j]) / (t[w, i] - t[w, i - 1])
    b = (k[w, i + 1, j] - k[w, i, j]) / (t[w, i + 1] - t[w, i])
    if a * b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


@wp.func
def spline(k: wp.array3d(dtype=float), t: wp.array2d(dtype=float), w: int, j: int, x: float) -> float:
    if x <= t[w, 0]:
        return k[w, 0, j]
    for i in range(7):
        if x < t[w, i + 1]:
            h = t[w, i + 1] - t[w, i]
            s = (x - t[w, i]) / h
            s2 = s * s
            s3 = s2 * s
            return ((2.0 * s3 - 3.0 * s2 + 1.0) * k[w, i, j] + (s3 - 2.0 * s2 + s) * h * slope(k, t, w, i, j)
                    + (3.0 * s2 - 2.0 * s3) * k[w, i + 1, j] + (s3 - s2) * h * slope(k, t, w, i + 1, j))
    return k[w, 7, j]


@wp.kernel
def control_kernel(
    ids: Ids, step: wp.array(dtype=int), body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector), body_com: wp.array(dtype=wp.vec3), body_mass: wp.array(dtype=float),
    knots: wp.array3d(dtype=float), times: wp.array2d(dtype=float), gains: wp.array4d(dtype=float),
    fb_dof: wp.array(dtype=int), assist: wp.array(dtype=float), noise: wp.array2d(dtype=float),
    target: wp.array(dtype=float), body_f: wp.array(dtype=wp.spatial_vector),
):
    w = wp.tid()
    t = float(step[0]) * 0.01
    b0 = w * ids.nb
    com = wp.vec3(0.0)
    vel = wp.vec3(0.0)
    m = float(0.0)
    for i in range(ids.n_robot):
        mi = body_mass[b0 + i]
        com += mi * wp.transform_point(body_q[b0 + i], body_com[b0 + i])
        vel += mi * wp.spatial_top(body_qd[b0 + i])
        m += mi
    com /= m
    vel /= m

    phase = 0
    if t > times[w, 1]:
        phase = 1
    if t > times[w, 4]:
        phase = 2
    if t > times[w, 6]:
        phase = 3
    sole = wp.vec3(0.05, 0.0, -0.06)
    lf = wp.transform_point(body_q[b0 + ids.l_foot], sole)
    rf = wp.transform_point(body_q[b0 + ids.r_foot], sole)
    support = lf
    if phase == 0 or phase == 3:
        support = 0.5 * (lf + rf)

    # Express everything in the pelvis heading frame.
    rot = wp.transform_get_rotation(body_q[b0 + ids.pelvis])
    fwd = wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0))
    fwd = wp.normalize(wp.vec3(fwd[0], fwd[1], 0.0))
    left = wp.vec3(-fwd[1], fwd[0], 0.0)
    up = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    om = wp.spatial_bottom(body_qd[b0 + ids.pelvis])
    off = com - support

    for j in range(19):
        target[w * ids.nq + 7 + j] = spline(knots, times, w, j, t)
    for f in range(6):
        axis = left
        rate = -wp.dot(om, fwd)
        if f >= 2:
            axis = fwd
            rate = wp.dot(om, left)
        u = (gains[w, phase, f, 0] * wp.dot(up, axis) + gains[w, phase, f, 1] * rate
             + gains[w, phase, f, 2] * wp.dot(off, axis) + gains[w, phase, f, 3] * wp.dot(vel, axis))
        target[w * ids.nq + 7 + fb_dof[f]] += wp.clamp(u, -0.5, 0.5)

    # Training wheels (off in the final result) and random shoves for robustness.
    s = assist[0]
    tq = s * (400.0 * wp.cross(up, wp.vec3(0.0, 0.0, 1.0)) - 40.0 * wp.vec3(om[0], om[1], 0.0))
    fo = s * (-300.0 * wp.vec3(off[0], off[1], 0.0) - 80.0 * wp.vec3(vel[0], vel[1], 0.0))
    if t > noise[w, 2] and t < noise[w, 2] + 0.1:
        fo += wp.vec3(noise[w, 0], noise[w, 1], 0.0)
    body_f[b0 + ids.pelvis] = wp.spatial_vector(fo, tq)


@wp.kernel
def metric_kernel(
    ids: Ids, step: wp.array(dtype=int), steps: int, body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector), body_com: wp.array(dtype=wp.vec3), joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float), target: wp.array(dtype=float), ke: wp.array(dtype=float), yaw0: wp.array(dtype=float),
    limit: wp.array(dtype=float), vlim: wp.array(dtype=float), qlo: wp.array(dtype=float), qhi: wp.array(dtype=float),
    mt: Metrics,
):
    w = wp.tid()
    t = float(step[0]) * 0.01
    b0 = w * ids.nb
    pelvis = body_q[b0 + ids.pelvis]
    pp = wp.transform_get_translation(pelvis)
    tors = wp.quat_rotate(wp.transform_get_rotation(pelvis), wp.vec3(0.0, 0.0, 1.0))
    if mt.fall_t[w] > 1.0e3 and (pp[2] < 0.6 or tors[2] < 0.35 or wp.isnan(pp[2])):
        mt.fall_t[w] = t
    if mt.fall_t[w] < 1.0e3:
        return

    bag = body_q[b0 + ids.bag]
    top = wp.transform_point(bag, wp.vec3(0.0, 0.0, ids.bag_top))
    bot = wp.transform_point(bag, wp.vec3(0.0, 0.0, ids.bag_bottom))
    rk = body_q[b0 + ids.r_knee]
    rf = body_q[b0 + ids.r_foot]
    lk = body_q[b0 + ids.l_knee]
    lf = body_q[b0 + ids.l_foot]

    # Kicking limb: three shin points (r = 5 cm) and two foot points.
    if mt.hit_t[w] > 1.0e3:
        best = float(1.0e3)
        bp = wp.vec3(0.0)
        bi = int(0)
        for i in range(5):
            body = ids.r_knee
            r = 0.05
            local = wp.vec3(0.0, 0.0, -0.08 - 0.13 * float(i))
            if i >= 3:
                body = ids.r_foot
                r = 0.02
                local = wp.vec3(0.05 + 0.12 * float(i - 3), 0.0, -0.05)
            p = wp.transform_point(body_q[b0 + body], local)
            g = seg_dist(p, top, bot) - ids.bag_radius - r
            if g < best:
                best = g
                bp = p
                bi = body
        mt.min_gap[w] = wp.min(mt.min_gap[w], best)
        if best < 0.01:
            qd = body_qd[b0 + bi]
            c = wp.transform_point(body_q[b0 + bi], body_com[b0 + bi])
            v = wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), bp - c)
            d = 0.5 * (top + bot) - pp
            d = wp.normalize(wp.vec3(d[0], d[1], 0.0))
            mt.hit_t[w] = t
            mt.hit_vel[w] = v
            mt.hit_pos[w] = bp
            mt.hit_sweep[w] = wp.dot(v, wp.vec3(-d[1], d[0], 0.0))

    mt.swing[w] = wp.max(mt.swing[w], wp.acos(wp.clamp(wp.normalize(top - bot)[2], -1.0, 1.0)))
    rfp = wp.transform_get_translation(rf)
    lfp = wp.transform_get_translation(lf)
    mt.foot_peak[w] = wp.max(mt.foot_peak[w], rfp[2])
    mt.hop[w] = wp.max(mt.hop[w], lfp[2] - 0.062)
    rkp = wp.transform_get_translation(rk)
    lkp = wp.transform_get_translation(lk)
    rtoe = wp.transform_point(rf, wp.vec3(0.17, 0.0, -0.05))
    ltoe = wp.transform_point(lf, wp.vec3(0.17, 0.0, -0.05))
    lg = wp.min(leg_dist(rkp, rfp, lkp, lfp), leg_dist(rfp, rtoe, lkp, lfp))
    lg = wp.min(lg, wp.min(leg_dist(rfp, rtoe, lfp, ltoe), leg_dist(rkp, rfp, lfp, ltoe)))
    mt.legs_gap[w] = wp.min(mt.legs_gap[w], lg)

    o = float(0.0)
    o = wp.min(seg_dist(pp + 0.4 * tors, top, bot) - 0.15, seg_dist(pp, top, bot) - 0.12)
    o = wp.min(o, wp.min(seg_dist(lkp, top, bot), seg_dist(ltoe, top, bot)) - 0.06)
    for e in range(2):
        el = body_q[b0 + ids.l_elbow]
        if e == 1:
            el = body_q[b0 + ids.r_elbow]
        o = wp.min(o, seg_dist(wp.transform_point(el, wp.vec3(0.25, 0.0, 0.0)), top, bot) - 0.05)
        o = wp.min(o, seg_dist(wp.transform_get_translation(el), top, bot) - 0.05)
    mt.body_gap[w] = wp.min(mt.body_gap[w], o - ids.bag_radius)

    f = wp.quat_rotate(wp.transform_get_rotation(pelvis), wp.vec3(1.0, 0.0, 0.0))
    yaw = wp.atan2(f[1], f[0]) - yaw0[w]
    mt.yaw_max[w] = wp.max(mt.yaw_max[w], wp.atan2(wp.sin(yaw), wp.cos(yaw)))
    sat = float(0.0)
    for j in range(19):
        tau = ke[w * ids.nd + 6 + j] * (target[w * ids.nq + 7 + j] - joint_q[w * ids.nq + 7 + j])
        sat += wp.min(wp.abs(tau) / limit[w * ids.nd + 6 + j], 2.0) / 19.0
        dof = w * ids.nd + 6 + j
        x = joint_q[w * ids.nq + 7 + j]
        mt.over_speed[w] = wp.max(mt.over_speed[w], wp.abs(joint_qd[dof]) / vlim[dof])
        mt.over_range[w] = wp.max(mt.over_range[w], wp.max(x - qhi[dof], qlo[dof] - x))
    mt.effort[w] += sat * 0.01

    if step[0] >= steps - 100:
        v2 = float(0.0)
        for j in range(25):
            x = joint_qd[w * ids.nd + j]
            v2 += wp.min(x * x, 25.0)
        mt.end_vel[w] += v2
        mt.end_tilt[w] += 1.0 - tors[2]
        mt.end_feet[w] += wp.max(rfp[2] - 0.07, 0.0) + wp.max(lfp[2] - 0.07, 0.0)
        mt.end_n[w] += 1.0


@wp.kernel
def tick(step: wp.array(dtype=int)):
    step[0] = step[0] + 1


class Rollout:
    """Reusable batch of worlds. Construct once, call `run` many times."""

    def __init__(self, worlds: int, duration: float, bag: robot.BagConfig, visuals: bool = False,
                 substeps: int = SUBSTEPS):
        assert substeps % 2 == 0, "state buffers must end each control step where they started"
        self.substeps = substeps
        self.n, self.steps, self.bag = worlds, round(duration / CONTROL_DT), bag
        self.scene = sc = robot.build(worlds, bag, visuals)
        self.model = m = sc.model
        self.solver = robot.make_solver(sc)
        self.s0, self.s1, self.control = m.state(), m.state(), m.control()
        b = sc.body
        ids = Ids()
        ids.nq, ids.nd, ids.nb, ids.n_robot = sc.nq, sc.nd, sc.nb, b["heavy_bag"]
        ids.pelvis, ids.torso, ids.bag = b["pelvis"], b["torso_link"], b["heavy_bag"]
        ids.l_knee, ids.r_knee = b["left_knee_link"], b["right_knee_link"]
        ids.l_foot, ids.r_foot = b["left_ankle_link"], b["right_ankle_link"]
        ids.l_elbow, ids.r_elbow = b["left_elbow_link"], b["right_elbow_link"]
        _, size = robot._bag_meshes(bag)
        ids.bag_radius = size["radius"]
        ids.bag_top, ids.bag_bottom = size["top"] - size["radius"], size["bottom"] + size["radius"]
        self.ids = ids
        self.step_i = wp.zeros(1, dtype=int)
        self.knots = wp.zeros((worlds, 8, 19), dtype=float)
        self.times = wp.zeros((worlds, 8), dtype=float)
        self.gains = wp.zeros((worlds, PHASES, N_FB, N_IN), dtype=float)
        self.fb = wp.array([sc.joint_names.index(n) for n in LATERAL + SAGITTAL], dtype=int)
        self.assist = wp.zeros(1, dtype=float)
        self.noise = wp.zeros((worlds, 3), dtype=float)
        self.yaw0 = wp.zeros(worlds, dtype=float)
        self.mt = Metrics()
        for name in Metrics.vars:
            dtype = wp.vec3 if name in ("hit_vel", "hit_pos") else float
            setattr(self.mt, name, wp.zeros(worlds, dtype=dtype))
        with wp.ScopedCapture() as cap:
            self._step()
        self.graph = cap.graph

    def _step(self):
        m, i = self.model, self.ids
        wp.launch(control_kernel, self.n, [i, self.step_i, self.s0.body_q, self.s0.body_qd, m.body_com,
                  m.body_mass, self.knots, self.times, self.gains, self.fb, self.assist, self.noise],
                  [self.control.joint_target_q, self.s0.body_f])
        wp.copy(self.s1.body_f, self.s0.body_f)
        for _ in range(self.substeps):
            self.solver.step(self.s0, self.s1, self.control, None, CONTROL_DT / self.substeps)
            self.s0, self.s1 = self.s1, self.s0
        wp.launch(tick, 1, [self.step_i])
        wp.launch(metric_kernel, self.n, [i, self.step_i, self.steps, self.s0.body_q, self.s0.body_qd, m.body_com,
                  self.s0.joint_q, self.s0.joint_qd, self.control.joint_target_q, m.joint_target_ke, self.yaw0,
                  m.joint_effort_limit, m.joint_velocity_limit, m.joint_limit_lower, m.joint_limit_upper], [self.mt])

    def reset(self, knots, times, gains, base, assist=0.0, noise=None):
        """knots [n, 8, 19], times [n, 8], base [n, 4] = x, y, z, yaw of the pelvis at t = 0."""
        q = self.model.joint_q.numpy().reshape(self.n, -1).copy()
        q[:, :3] = base[:, :3]
        q[:, 3:7] = np.c_[np.zeros((self.n, 2)), np.sin(base[:, 3] / 2), np.cos(base[:, 3] / 2)]
        q[:, 7:26] = knots[:, 0]
        self.solver.reset(self.s0)  # clears warm starts, but also restores the default pose: keep first
        self.s0.joint_q.assign(q.astype(np.float32).flatten())
        self.s0.joint_qd.zero_()
        self.s1.assign(self.s0)
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.step_i.zero_()
        self.knots.assign(np.ascontiguousarray(knots, dtype=np.float32))
        self.times.assign(times.astype(np.float32))
        self.gains.assign(gains.astype(np.float32))
        self.assist.fill_(assist)
        self.noise.assign(np.zeros((self.n, 3), np.float32) if noise is None else noise.astype(np.float32))
        self.yaw0.assign(base[:, 3].astype(np.float32))
        for name in Metrics.vars:
            getattr(self.mt, name).fill_(1.0e6 if name in ("fall_t", "hit_t", "min_gap", "legs_gap", "body_gap") else 0.0)

    def step(self):
        wp.capture_launch(self.graph)

    def run(self):
        for _ in range(self.steps):
            self.step()
        return self.metrics()

    def metrics(self):
        return {name: getattr(self.mt, name).numpy().copy() for name in Metrics.vars}
