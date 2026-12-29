"""Reinforcement-learning environment: Newton physics in, PyTorch tensors out, everything on the GPU.

The policy runs at 50 Hz and outputs a correction to the reference pose. An episode plays one reference motion and
then holds the guard. `tasks` selects which motions are trained; "guard" is standing still while being pushed.
A combo plays four strikes in a row. To the policy each one looks exactly like that strike on its own.
"""

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import warp as wp
from rsl_rl.env import VecEnv
from tensordict import TensorDict

import newton
from g1_combo import ik, motion_checks, motions
from g1_combo.sim import CONDITIONS, CONTROL_DT, NJ, Sim

TASKS = ("guard", "jab", "cross", "switch_kick", "rear_kick_head", "rear_kick_leg")
COMBOS = {f"combo_{end}": ("jab", "cross", "switch_kick", f"rear_kick_{end}") for end in ("head", "leg")}
# Differences between worlds in training with `train.py --vary`: a little wider than the test in robustness.py.
VARIATION = {"friction": (0.4, 1.2), "robot_mass": (0.85, 1.15), "bag_mass": (0.6, 1.8), "motor": (0.8, 1.1),
             "bag_x": (-0.11, 0.11), "bag_y": (-0.11, 0.11)}
SWING_FRAMES = 8
RECORDED = ("landed", "touched", "hit_speed", "hit_height", "top_speed", "peak_force")
SPEED_MARGIN = 0.95  # share of the joint speed limit a strike may use
TRACKED = ("torso_link", "left_elbow_roll_link", "right_elbow_roll_link", "left_knee_link", "right_knee_link",
           "left_ankle_roll_link", "right_ankle_roll_link")


@dataclass
class EnvConfig:
    tasks: tuple = ("guard",)
    guard_seconds: float = 8.0
    hold_seconds: float = 1.5  # guard held after a strike
    combo_hold_seconds: float = 3.0
    action_scale: float = 0.25  # rad per unit of action
    start_anywhere: bool = True  # begin strikes at a random point of the motion
    push_speed: float = 0.8  # largest sudden change of pelvis velocity [m/s]
    push_every: tuple = (1.5, 3.5)  # seconds between pushes
    joint_noise: float = 0.05
    tilt_noise: float = 0.05
    max_distance: float = 0.6  # pelvis drift from the reference that ends the episode [m]
    vary: dict = field(default_factory=dict)  # condition name -> (low, high), drawn once per world; see sim.CONDITIONS
    rewards: dict = field(default_factory=lambda: {
        # positive terms, each between 0 and 1 per step
        "joints": 0.25, "root": 0.25, "links": 0.35, "upright": 0.15,
        # strike bonus, paid once at first contact: up to this value
        "strike": 40.0,
        # following the last SWING_FRAMES steps of the swing into the bag
        "swing": 2.0,
        # penalties
        "action_rate": -0.01, "torque": -0.05, "over_speed": -5.0, "foot_slip": -0.2, "self_collision": -1.0,
        "wrong_contact": -1.0, "fall": -20.0,
    })


def quat_rotate(q, v):
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def quat_unrotate(q, v):
    return quat_rotate(torch.cat([-q[..., :3], q[..., 3:]], -1), v)


def quat_multiply(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return torch.cat([aw * bv + bw * av + torch.linalg.cross(av, bv), aw * bw - (av * bv).sum(-1, keepdim=True)], -1)


def quat_angle(a, b):
    """Rotation angle between two orientations [rad]."""
    return 2.0 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0))


class Reference:
    """The motions at 50 Hz, and for each chosen task the order in which it plays them.

    `q`, `qd`, `links` are indexed [skill, local frame], where skill is a row of TASKS. A task is a timeline:
    `skill`, `local` and `stage` (which strike of the combo) are indexed [task, frame].
    """

    def __init__(self, cfg: EnvConfig, device):
        k, step = ik.body(), round(CONTROL_DT * motions.RATE)
        used = [t for c in cfg.tasks for t in COMBOS.get(c, (c,))]
        clips = motions.all_motions() if set(used) - {"guard"} else {}
        still_pose = motions.guard_pose()[None]
        poses = [clips[t].q if t in clips and t in used else still_pose for t in TASKS]
        moving = [(len(p) - 1) // step for p in poses]
        self.moving = torch.tensor(moving, device=device)  # frames in each motion

        lines = []
        for c in cfg.tasks:
            order = [TASKS.index(t) for t in COMBOS.get(c, (c,))]
            seconds = cfg.guard_seconds if c == "guard" else cfg.combo_hold_seconds if c in COMBOS else cfg.hold_seconds
            frames = [moving[i] for i in order]
            frames[-1] += round(seconds / CONTROL_DT) + 1
            lines.append(np.concatenate([np.stack([np.full(f, i), np.arange(f), np.full(f, j)])
                                         for j, (i, f) in enumerate(zip(order, frames))], 1))
        self.length = torch.tensor([l.shape[1] - 1 for l in lines], device=device)
        self.active = torch.tensor([sum(moving[TASKS.index(t)] for t in COMBOS.get(c, (c,))) for c in cfg.tasks],
                                   device=device)  # frames before the final hold
        longest = int(self.length.max()) + 1
        lines = np.stack([np.pad(l, ((0, 0), (0, longest - l.shape[1])), mode="edge") for l in lines])
        self.skill, self.local, self.stage = (torch.tensor(lines[:, i], device=device) for i in range(3))

        n = int(self.local.max()) + 1
        q, qd, links = [], [], []
        ids = [k.link[l] for l in TRACKED]
        for p in poses:
            p = np.repeat(p, 2, 0) if len(p) == 1 else p
            rot, pos, axis, _ = k.fk(p)
            rate = np.gradient(p, 1.0 / motions.RATE, axis=0)
            pelvis_com = pos[:, 0] + rot[:, 0] @ k.com[0]
            spin = np.einsum("fj,fjc->fc", rate[:, 3:6], axis[:, 3:6])
            v = np.c_[np.gradient(pelvis_com, 1.0 / motions.RATE, axis=0), spin, rate[:, 6:]]
            frames = np.minimum(np.arange(n) * step, len(p) - 1)
            still = np.arange(n) * step >= len(p) - 1
            v = np.where(still[:, None], 0.0, v[frames])
            q.append(k.to_sim(p)[frames])
            qd.append(v)
            links.append(pos[frames][:, ids])

        def tensor(x):
            return torch.tensor(np.stack(x), dtype=torch.float32, device=device)

        self.q, self.qd, self.links = tensor(q), tensor(qd), tensor(links)


class StrikeEnv(VecEnv):
    def __init__(self, num_envs: int, cfg: EnvConfig | None = None, visuals: bool = False, seed: int = 0):
        cfg = cfg or EnvConfig()
        unknown = set(cfg.tasks) - set(TASKS) - set(COMBOS)
        if unknown:
            raise ValueError(f"unknown tasks {unknown}")
        self.settings, self.cfg = cfg, asdict(cfg)
        self.num_envs, self.num_actions = num_envs, NJ
        self.sim = sim = Sim(num_envs, visuals=visuals)
        self.device = d = torch.device(str(sim.model.device))
        self.rng = torch.Generator(device=d).manual_seed(seed)
        n, m = num_envs, sim.model

        # Live views of the simulator's memory: no copies.
        self.q = wp.to_torch(sim.s0.joint_q).view(n, -1)
        self.qd = wp.to_torch(sim.s0.joint_qd).view(n, -1)
        self.body_q = wp.to_torch(sim.s0.body_q).view(n, sim.nb, 7)
        self.body_qd = wp.to_torch(sim.s0.body_qd).view(n, sim.nb, 6)  # centre-of-mass velocity, angular velocity
        self.target = wp.to_torch(sim.control.joint_target_q).view(n, -1)
        self.bag_force = wp.to_torch(sim.bag_force)
        self.body_com = wp.to_torch(m.body_com).view(n, sim.nb, 3)
        self._world_mask = wp.zeros(n + 1, dtype=wp.bool, device=m.device)
        self._art_mask = wp.zeros(m.articulation_count, dtype=wp.bool, device=m.device)
        assert m.articulation_count == 2 * n  # robot and bag
        self._world_mask_t, self._art_mask_t = wp.to_torch(self._world_mask), wp.to_torch(self._art_mask)

        def per_joint(a):
            return wp.to_torch(a).view(n, -1)[:, 6:6 + NJ]

        self.ke, self.kd = per_joint(m.joint_target_ke), per_joint(m.joint_target_kd)
        self.effort, self.speed_limit = per_joint(m.joint_effort_limit), per_joint(m.joint_velocity_limit)[0].clone()
        self.guard = torch.tensor(ik.body().to_sim(motions.guard_pose())[0, 7:], dtype=torch.float32, device=d)
        self.ref = Reference(cfg, d)
        self._setup_strikes(cfg, d)
        self._setup_self_collision(d)
        self.links = torch.tensor([sim.body[l] for l in TRACKED], device=d)
        self.feet = torch.tensor([sim.body[f"{s}_ankle_roll_link"] for s in ("left", "right")], device=d)
        self.bag = sim.body["heavy_bag"]

        self.max_episode_length = int(self.ref.length.max())
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        self.task = torch.zeros(n, dtype=torch.long, device=d)  # index into cfg.tasks
        self.frame = torch.zeros(n, dtype=torch.long, device=d)
        self.skill = torch.zeros(n, dtype=torch.long, device=d)  # row of TASKS being performed now
        self.stage = torch.zeros(n, dtype=torch.long, device=d)  # which strike of the combo that is
        self.push_in = torch.zeros(n, dtype=torch.long, device=d)
        self.action = torch.zeros(n, NJ, device=d)
        self.touched = torch.zeros(n, dtype=torch.bool, device=d)  # has the bag been hit during this strike?
        self.landed = torch.zeros(n, dtype=torch.bool, device=d)  # ... by the right limb, in the right zone?
        self.top_speed = torch.zeros(n, device=d)  # fastest joint before the hit, as a fraction of its limit
        self.hit_speed = torch.zeros(n, device=d)
        self.hit_height = torch.zeros(n, device=d)
        self.bag_shift = torch.zeros(n, 3, device=d)
        if cfg.vary:
            self.set_conditions({k: self._uniform((n,), *r) for k, r in cfg.vary.items()})
        self.record = {k: torch.zeros(n, 4, device=d) for k in RECORDED}  # outcome of each strike of the episode
        self.reset()

    # --- setup ---

    def _setup_strikes(self, cfg, d):
        """Per skill (row of TASKS): which limb must land, where, and in which direction."""
        parts, nt = self.sim.parts, len(TASKS)
        self.is_strike = torch.tensor([t != "guard" for t in TASKS], device=d)
        self.good_part = torch.zeros(nt, len(parts), dtype=torch.bool, device=d)
        self.allowed_part = torch.zeros(nt, len(parts), dtype=torch.bool, device=d)
        self.strike_body = torch.zeros(nt, dtype=torch.long, device=d)
        self.strike_local, self.strike_into = torch.zeros(nt, 3, device=d), torch.zeros(nt, 3, device=d)
        self.strike_height, self.strike_speed = torch.zeros(nt, device=d), torch.ones(nt, device=d)
        self.impact_frame = torch.full((nt,), -1, device=d)
        self.strike_path = torch.zeros(nt, self.ref.q.shape[1], 3, device=d)  # where the striking point should be
        clips = motions.all_motions() if set(cfg.tasks) - {"guard"} else {}
        for i, t in enumerate(TASKS):
            if t not in clips:
                continue
            m, side = clips[t], clips[t].part.split("_")[0]
            kick = "shin" in m.part
            good = [f"{side}_shin", f"{side}_instep"] if kick else [f"{side}_fist"]
            also = [f"{side}_ankle_roll_link"] if kick else []
            self.good_part[i, [parts.index(p) for p in good]] = True
            self.allowed_part[i, [parts.index(p) for p in good + also]] = True
            self.strike_body[i] = self.sim.body[m.strike.link]
            self.strike_local[i] = torch.tensor(m.strike.local, device=d)
            self.strike_into[i] = torch.tensor(motions.strike_target(m.strike)[1], dtype=torch.float32, device=d)
            self.strike_height[i] = m.strike.height
            r = motion_checks.check(m)
            self.strike_speed[i] = r["speed_into_bag_m_s"]
            self.impact_frame[i] = round(r["impact_time_s"] / CONTROL_DT)
            link = ik.body().link[m.strike.link]
            rot, pos, *_ = ik.body().fk(m.q[:: round(CONTROL_DT * motions.RATE)])
            path = torch.tensor(pos[:, link] + rot[:, link] @ np.array(m.strike.local), dtype=torch.float32, device=d)
            self.strike_path[i] = path[torch.arange(self.strike_path.shape[1], device=d).clamp(max=len(path) - 1)]

    def _setup_self_collision(self, d):
        names = list(motion_checks.CAPSULES)
        spec = [motion_checks.CAPSULES[n] for n in names]
        self.cap_body = torch.tensor([self.sim.body[s[0]] for s in spec], device=d)
        self.cap_a = torch.tensor([s[1] for s in spec], dtype=torch.float32, device=d)
        self.cap_b = torch.tensor([s[2] for s in spec], dtype=torch.float32, device=d)
        self.pair = torch.tensor([[names.index(a), names.index(b)] for a, b in motion_checks.PAIRS], device=d)
        r = torch.tensor([s[3] for s in spec], dtype=torch.float32, device=d)
        self.pair_radius = r[self.pair].sum(1)

    # --- helpers ---

    def _uniform(self, shape, low=-1.0, high=1.0):
        return torch.rand(shape, generator=self.rng, device=self.device) * (high - low) + low

    def _reference(self, ahead: int = 0):
        f = torch.minimum(self.frame + ahead, self.ref.length[self.task])
        at = self.ref.skill[self.task, f], self.ref.local[self.task, f]
        return self.ref.q[at], self.ref.qd[at], self.ref.links[at]

    def _local(self):
        """Frames since the current strike began."""
        return self.ref.local[self.task, torch.minimum(self.frame, self.ref.length[self.task])]

    def _begin_strike(self, ids):
        """Point the listed worlds at the strike their timeline has reached, with a clean slate."""
        at = self.task[ids], torch.minimum(self.frame[ids], self.ref.length[self.task[ids]])
        self.skill[ids], self.stage[ids] = self.ref.skill[at], self.ref.stage[at]
        self.touched[ids] = self.landed[ids] = False
        self.hit_speed[ids] = self.hit_height[ids] = self.top_speed[ids] = 0.0

    def _point_velocity(self, body, local):
        """World position and velocity of a point fixed on one link per world."""
        w = torch.arange(self.num_envs, device=self.device)
        x, v = self.body_q[w, body], self.body_qd[w, body]
        p = x[:, :3] + quat_rotate(x[:, 3:], local)
        com = x[:, :3] + quat_rotate(x[:, 3:], self.body_com[w, body])
        return p, v[:, :3] + torch.linalg.cross(v[:, 3:], p - com)

    def self_clearance(self):
        """Smallest gap between any two body parts that should not touch [m]."""
        x = self.body_q[:, self.cap_body]
        a = x[..., :3] + quat_rotate(x[..., 3:], self.cap_a.expand(self.num_envs, -1, -1))
        b = x[..., :3] + quat_rotate(x[..., 3:], self.cap_b.expand(self.num_envs, -1, -1))
        i, j = self.pair[:, 0], self.pair[:, 1]
        u, v, w = b[:, i] - a[:, i], b[:, j] - a[:, j], a[:, i] - a[:, j]
        uu, uv, vv = (u * u).sum(-1) + 1e-9, (u * v).sum(-1), (v * v).sum(-1) + 1e-9
        uw, vw = (u * w).sum(-1), (v * w).sum(-1)
        s = ((uv * vw - vv * uw) / (uu * vv - uv * uv).clamp(min=1e-9)).clamp(0, 1)
        t = ((uv * s + vw) / vv).clamp(0, 1)
        s = ((uv * t - uw) / uu).clamp(0, 1)
        gap = (w + s[..., None] * u - t[..., None] * v).norm(dim=-1) - self.pair_radius
        return gap.min(1).values

    def set_conditions(self, values: dict):
        """Different physics per world; see `Sim.set_conditions`. Takes full effect at the next reset."""
        self.conditions = values
        self.sim.set_conditions(values)
        for i, k in enumerate(("bag_x", "bag_y")):
            self.bag_shift[:, i] = values.get(k, CONDITIONS[k])

    # --- episode control ---

    def reset(self):
        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        self.obs = self._observe()
        return self.obs, {}

    def _reset(self, mask):
        """Restart the masked worlds on a random task, at a random point of its motion, slightly disturbed."""
        ids = mask.nonzero()[:, 0]
        if len(ids) == 0:
            return
        c, n = self.settings, len(ids)
        self.task[ids] = torch.randint(len(c.tasks), (n,), generator=self.rng, device=self.device)
        task = self.task[ids]
        start = torch.zeros(n, dtype=torch.long, device=self.device)
        if c.start_anywhere:
            # Half of the strikes start from the beginning, so the full motion is always practised.
            pick = (self._uniform((n,), 0, 1) * self.ref.active[task]).long()
            start = torch.where((self.ref.active[task] > 0) & (self._uniform((n,), 0, 1) < 0.5), pick, start)
        self.frame[ids] = start
        self.episode_length_buf[ids] = 0
        at = self.ref.skill[task, start], self.ref.local[task, start]
        q, qd = self.ref.q[at].clone(), self.ref.qd[at].clone()
        q[:, 7:] += c.joint_noise * self._uniform((n, NJ))
        half = 0.5 * c.tilt_noise * self._uniform((n, 3))
        q[:, 3:7] = quat_multiply(torch.cat([half, torch.ones(n, 1, device=self.device)], 1), q[:, 3:7])
        q[:, 3:7] /= q[:, 3:7].norm(dim=1, keepdim=True)
        self.q[ids, :30] = q
        self.q[ids, 30:34] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.qd[ids, :29] = qd
        self.qd[ids, 29:] = 0.0
        self.target[ids, 7:30] = q[:, 7:]
        self.action[ids] = 0.0
        self._begin_strike(ids)
        for v in self.record.values():
            v[ids] = 0.0
        self._schedule_push(ids)

        self._world_mask_t[:-1] = mask
        self._art_mask_t[:] = mask.repeat_interleave(2)
        self.sim.solver.reset(self.sim.s0, world_mask=self._world_mask, flags=0)  # clears warm starts only
        newton.eval_fk(self.sim.model, self.sim.s0.joint_q, self.sim.s0.joint_qd, self.sim.s0, mask=self._art_mask)

    def _schedule_push(self, ids):
        lo, hi = self.settings.push_every
        self.push_in[ids] = (self._uniform((len(ids),), lo, hi) / CONTROL_DT).long()

    def push(self, mask, velocity):
        """Add a sudden horizontal velocity [m/s] to the pelvis of the masked worlds."""
        self.qd[:, :2] += velocity * mask[:, None]

    def _random_pushes(self):
        self.push_in -= 1
        due = self.push_in <= 0
        if self.settings.push_speed > 0 and due.any():
            angle = self._uniform((self.num_envs,), 0, 2 * np.pi)
            size = self._uniform((self.num_envs,), 0, self.settings.push_speed)
            self.push(due, torch.stack([angle.cos(), angle.sin()], 1) * size[:, None])
            self._schedule_push(due.nonzero()[:, 0])

    # --- one 50 Hz step ---

    def step(self, actions):
        actions = actions.clamp(-6.0, 6.0)
        self.target[:, 7:30] = self._reference(1)[0][:, 7:] + self.settings.action_scale * actions
        _, self.limb_velocity = self._point_velocity(self.strike_body[self.skill], self.strike_local[self.skill])
        self.limb_velocity = self.limb_velocity.clone()  # speed just before any impact in this step
        self.sim.step()
        self.frame += 1
        self.episode_length_buf += 1

        pelvis = self.q[:, :3]
        ref_q, _, _ = self._reference()
        up = quat_rotate(self.q[:, 3:7], torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3))
        ref_up = quat_rotate(ref_q[:, 3:7], torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3))
        lean = (up * ref_up).sum(1)
        broken = ~torch.isfinite(self.q).all(1) | ~torch.isfinite(self.qd).all(1)
        fell = (lean < 0.5) | (pelvis[:, 2] < 0.45) | ((pelvis - ref_q[:, :3]).norm(dim=1) > self.settings.max_distance) | broken
        timeout = (self.frame >= self.ref.length[self.task]) & ~fell

        terms = self._rewards(actions, fell, lean)
        weights = {k: self.settings.rewards.get(k, 0.0) for k in terms}  # older runs lack newer terms
        reward = torch.nan_to_num(sum(weights[k] * v for k, v in terms.items()))
        self.action = actions.clone()
        self._keep_record()
        done = fell | timeout
        log = {f"/reward/{k}": torch.nan_to_num(weights[k] * v).mean() for k, v in terms.items()}
        if done.any():
            log["/episode/survived"] = timeout[done].float().mean()
        self.last = {"fell": fell, "timeout": timeout, "landed": self.landed.clone(), "touched": self.touched.clone(),
                     "hit_speed": self.hit_speed.clone(), "hit_height": self.hit_height.clone(),
                     "top_speed": self.top_speed.clone(), "task": self.task.clone(),
                     "record": {k: v.clone() for k, v in self.record.items()}}
        reached = self.ref.stage[self.task, torch.minimum(self.frame, self.ref.length[self.task])]
        following = reached != self.stage
        ended = self.is_strike[self.skill] & (done | following)
        if ended.any():
            log["/episode/landed"] = self.landed[ended].float().mean()
        self._begin_strike((following & ~done).nonzero()[:, 0])
        self._reset(done)
        self._random_pushes()
        self.obs = self._observe()
        return self.obs, reward, done.long(), {"time_outs": timeout, "log": log}

    def _keep_record(self):
        w = torch.arange(self.num_envs, device=self.device)
        for k in RECORDED[:-1]:
            self.record[k][w, self.stage] = getattr(self, k).float()
        peak = self.record["peak_force"]
        peak[w, self.stage] = torch.maximum(peak[w, self.stage], self.bag_force.max(1).values)

    def _rewards(self, actions, fell, lean) -> dict:
        ref_q, ref_qd, ref_links = self._reference()
        joints = self.q[:, 7:30]
        links = self.body_q[:, self.links, :3]
        torque = (self.ke * (self.target[:, 7:30] - joints) - self.kd * self.qd[:, 6:29]).clamp(-self.effort, self.effort)
        foot_x, foot_v = self.body_q[:, self.feet], self.body_qd[:, self.feet]
        on_floor = foot_x[..., 2] < 0.045
        return {
            "joints": torch.exp(-(joints - ref_q[:, 7:]).square().mean(1) / 0.06),
            "root": torch.exp(-(self.q[:, :3] - ref_q[:, :3]).square().sum(1) / 0.04
                              - quat_angle(self.q[:, 3:7], ref_q[:, 3:7]).square() / 0.25),
            "links": torch.exp(-(links - ref_links).square().sum(-1).mean(1) / 0.02),
            "upright": lean.clamp(min=0.0),
            "strike": self._strike_bonus(),  # updates landed, which swing reads
            "swing": self._swing(),
            "action_rate": (actions - self.action).square().mean(1),
            "torque": (torque / self.effort).square().mean(1),
            "over_speed": (self.qd[:, 6:29].abs() / self.speed_limit - 0.9).clamp(min=0.0).sum(1),
            "foot_slip": (foot_v[..., :2].norm(dim=-1) * on_floor).clamp(max=2.0).sum(1),
            "self_collision": (-self.self_clearance() / 0.02).clamp(0.0, 1.0),
            "wrong_contact": ((self.bag_force > 0) & ~self.allowed_part[self.skill]).any(1).float(),
            "fall": fell.float(),
        }

    def _swing(self):
        """Closeness of the striking point to its path just before impact, so that stopping short does not pay."""
        local = self._local()
        left = self.impact_frame[self.skill] - local
        point, _ = self._point_velocity(self.strike_body[self.skill], self.strike_local[self.skill])
        path = self.strike_path[self.skill, local] + self.bag_shift
        close = torch.exp(-(point - path).square().sum(1) / 0.02)
        return torch.where(self.landed, torch.ones_like(close), close) * ((left >= 0) & (left < SWING_FRAMES))

    def _strike_bonus(self):
        """Paid once, on first contact, and only for the right limb, near the right height, moving into the bag.

        Nothing is paid if a joint went faster than its motor can: the solver does not enforce that limit.
        """
        hit = self.bag_force > 0
        first = hit.any(1) & ~self.touched
        # The step containing the hit is left out, because the impact itself can jolt a joint past its limit.
        fastest = (self.qd[:, 6:29].abs() / self.speed_limit).max(1).values
        self.top_speed = torch.where(self.touched | first, self.top_speed, torch.maximum(self.top_speed, fastest))
        part = self.bag_force.argmax(1)
        point, _ = self._point_velocity(self.strike_body[self.skill], self.strike_local[self.skill])
        speed = (self.limb_velocity * self.strike_into[self.skill]).sum(1).clamp(min=0.0)
        error = (point[:, 2] - self.strike_height[self.skill]).abs()
        good = first & self.is_strike[self.skill] & self.good_part[self.skill, part]
        self.touched |= first
        self.landed |= good & (error < 0.10) & (speed > 1.0)
        self.hit_speed = torch.where(first, speed, self.hit_speed)
        self.hit_height = torch.where(first, point[:, 2], self.hit_height)
        # The wide curve gives a hint of credit for a nearly right height; the narrow one rewards precision.
        aim = 0.5 * torch.exp(-(error / 0.08).square()) + 0.5 * torch.exp(-(error / 0.25).square())
        return good * (self.top_speed < SPEED_MARGIN) * aim * (speed / self.strike_speed[self.skill]).clamp(max=1.5)

    def _observe(self) -> TensorDict:
        n, root = self.num_envs, self.q[:, 3:7]
        ref_q, ref_qd, ref_links = self._reference(1)
        soon = self._reference(6)[0]
        heading = 2.0 * torch.atan2(root[:, 2], root[:, 3])
        flat = torch.stack([torch.zeros_like(heading), torch.zeros_like(heading), torch.sin(heading / 2),
                            torch.cos(heading / 2)], 1)
        down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(n, 3)
        bag_x, bag_v = self.body_q[:, self.bag], self.body_qd[:, self.bag]
        bag_com = bag_x[:, :3] + quat_rotate(bag_x[:, 3:], self.body_com[:, self.bag])
        turn = quat_multiply(torch.cat([-root[:, :3], root[:, 3:]], 1), ref_q[:, 3:7])
        turn = turn * torch.sign(turn[:, 3:] + 1e-9)
        task = torch.nn.functional.one_hot(self.skill, len(TASKS)).float()
        progress = (self._local() / self.ref.moving[self.skill].clamp(min=1)).clamp(max=1.0) * self.is_strike[self.skill]
        policy = torch.cat([
            quat_unrotate(root, down), quat_unrotate(root, self.qd[:, :3]), quat_unrotate(root, self.qd[:, 3:6]) * 0.25,
            self.q[:, 7:30] - self.guard, self.qd[:, 6:29] * 0.05, self.action,
            ref_q[:, 7:] - self.guard, soon[:, 7:] - self.guard, ref_qd[:, 6:] * 0.05,
            quat_unrotate(flat, ref_q[:, :3] - self.q[:, :3]), turn[:, :3], self.q[:, 2:3],
            quat_unrotate(flat, bag_com - self.q[:, :3]), quat_unrotate(flat, bag_v[:, :3]),
            task, progress[:, None], self.touched[:, None].float(),
        ], 1)
        links = self.body_q[:, self.links, :3]
        critic = torch.cat([
            (ref_links - links).flatten(1), self.body_qd[:, self.feet].flatten(1) * 0.2,
            self.body_q[:, self.feet, 2], (self.bag_force * 1e-3).clamp(max=5.0), self.self_clearance()[:, None],
            (self.ref.length[self.task] - self.frame)[:, None] * 0.01,
        ], 1)
        return TensorDict({"policy": torch.nan_to_num(policy).clamp(-20, 20),
                           "critic": torch.nan_to_num(critic).clamp(-20, 20)}, batch_size=[n], device=self.device)

    def get_observations(self) -> TensorDict:
        return self.obs
