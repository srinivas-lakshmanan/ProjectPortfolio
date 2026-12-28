"""CMA-ES search for a kick that lands and keeps the robot on its feet.

    python -m h1_kick.optimize --name kick --gens 300 --assist 1.0 --assist-end 0.0
"""

import argparse
import time
from pathlib import Path

import numpy as np
import warp as wp

from h1_kick import motion, robot
from h1_kick.sim import Rollout

OUT = Path(__file__).resolve().parents[1] / "outputs"


class CMA:
    """Plain (mu/mu_w, lambda)-CMA-ES."""

    def __init__(self, mean, sigma, pop, seed=0, diag=None):
        n = self.n = len(mean)
        self.m, self.s, self.s0, self.pop = mean.copy(), sigma, sigma, pop
        self.rng = np.random.default_rng(seed)
        w = np.log(pop / 2 + 0.5) - np.log(np.arange(1, pop // 2 + 1))
        self.w = w / w.sum()
        mu = self.mu = 1 / (self.w**2).sum()
        self.cs = (mu + 2) / (n + mu + 5)
        self.ds = 1 + 2 * max(0, np.sqrt((mu - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + mu / n) / (n + 4 + 2 * mu / n)
        self.c1 = 2 / ((n + 1.3) ** 2 + mu)
        self.cmu = min(1 - self.c1, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
        self.C = np.eye(n) if diag is None else np.diag(diag**2)
        self.ps, self.pc = np.zeros(n), np.zeros(n)
        self.chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

    def ask(self):
        d, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d, 1e-12))
        self.y = (self.rng.standard_normal((self.pop, self.n)) * self.D) @ self.B.T
        return self.m + self.s * self.y

    def tell(self, score):
        y = self.y[np.argsort(-score)[: len(self.w)]]
        yw = self.w @ y
        self.m = self.m + self.s * yw
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mu) * (self.B @ ((self.B.T @ yw) / self.D))
        self.pc = (1 - self.cc) * self.pc + np.sqrt(self.cc * (2 - self.cc) * self.mu) * yw
        self.C = (1 - self.c1 - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc) + self.cmu * (y.T * self.w) @ y
        self.C = 0.5 * (self.C + self.C.T)
        self.s = min(self.s0, self.s * np.exp(min(0.5, self.cs / self.ds * (np.linalg.norm(self.ps) / self.chi - 1))))  # capped: noisy scores otherwise inflate it


def score(m, T, z):
    """Higher is better. Staying up and hitting the bag are worth about the same."""
    up = m["fall_t"] > 1e3
    hit = m["hit_t"] < 1e3
    n = np.maximum(m["end_n"], 1)
    s = 15 * np.minimum(m["fall_t"], T) / T + 15 * up
    sweep = np.clip(m["hit_sweep"], -3, 4)
    height = np.exp(-(((m["hit_pos"][:, 2] - 0.8) / 0.25) ** 2))
    s += np.where(hit, 6 + 2.0 * sweep + 5 * height + 25 * np.minimum(m["swing"], 0.2), -6 * np.clip(m["min_gap"], 0, 1))
    s += 3 * np.clip(m["foot_peak"], 0, 0.8)
    s += 2 * np.clip(m["yaw_max"], 0, 1.2)
    s += up * (4 * np.exp(-0.3 * m["end_vel"] / n) + 4 * np.exp(-15 * m["end_tilt"] / n) + 4 * np.exp(-20 * m["end_feet"] / n))
    s -= 60 * np.clip(0.10 - m["legs_gap"], 0, 0.1) + 60 * np.clip(0.02 - m["body_gap"], 0, 0.15)
    s -= 40 * np.clip(m["hop"] - 0.03, 0, 0.2)
    s -= 60 * np.clip(m["over_speed"] - 0.95, 0, 0.5) + 100 * np.clip(m["over_range"] - 0.02, 0, 0.3)
    s -= 0.5 * m["effort"]
    s -= 0.01 * (z**2).sum(1)
    return np.nan_to_num(s, nan=-50.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="kick")
    p.add_argument("--init", default=None, help="checkpoint .npz to continue from")
    p.add_argument("--gens", type=int, default=200)
    p.add_argument("--pop", type=int, default=2048)
    p.add_argument("--reps", type=int, default=2, help="perturbed copies of every candidate")
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--assist", type=float, default=0.0)
    p.add_argument("--assist-end", type=float, default=0.0)
    p.add_argument("--push", type=float, default=30.0, help="random shove, N for 0.1 s")
    p.add_argument("--bag-mass", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    wp.config.quiet = True

    n = a.pop * a.reps
    sim = Rollout(n, a.duration, robot.BagConfig(mass=a.bag_mass))
    assert sim.scene.joint_names == motion.JOINTS
    lim = sim.model.joint_limit_lower.numpy()[6:25], sim.model.joint_limit_upper.numpy()[6:25]
    es = CMA(np.zeros(motion.DIM), a.sigma, a.pop, a.seed)
    if a.init:
        c = np.load(OUT / f"{a.init}.npz")
        es.m, es.C = c["mean"], c["C"] / np.mean(np.diag(c["C"]))
    rng = np.random.default_rng(a.seed + 1)
    t0 = time.time()
    for g in range(a.gens):
        z = es.ask()
        zz = np.repeat(z, a.reps, 0)
        knots, times, gains, base = motion.decode(zz, lim)
        # Common random numbers: every candidate faces the same disturbances.
        noise = np.c_[rng.normal(0, a.push, (a.reps, 2)), rng.uniform(0.2, a.duration - 1.5, a.reps)]
        jitter = rng.normal(0, 1, (a.reps, 4)) * [0.01, 0.01, 0, 0.02]
        noise[0, :2] = jitter[0] = 0
        base = base + np.tile(jitter, (a.pop, 1))
        ramp = max(0.0, 1 - g / (0.7 * a.gens))
        assist = a.assist_end + (a.assist - a.assist_end) * ramp
        sim.reset(knots, times, gains, base, assist, np.tile(noise, (a.pop, 1)))
        m = sim.run()
        s = score(m, a.duration, zz).reshape(a.pop, a.reps)
        es.tell(0.5 * s.mean(1) + 0.5 * s.min(1))
        if g % 10 == 0 or g == a.gens - 1:
            up, hit = m["fall_t"] > 1e3, m["hit_t"] < 1e3
            both = up & hit
            med = lambda k: np.median(m[k][both]) if both.any() else np.nan
            print(f"{g:4d} {time.time() - t0:5.0f}s a={assist:.2f} sig={es.s:.3f} best={s.mean(1).max():6.2f} "
                  f"med={np.median(s):6.2f} up={up.mean():.2f} hit={hit.mean():.2f} both={both.mean():.2f} "
                  f"sweep={med('hit_sweep'):.2f} z={np.median(m['hit_pos'][both, 2]) if both.any() else np.nan:.2f} "
                  f"swing={np.degrees(med('swing')):.1f}deg yaw={med('yaw_max'):.2f} legs={med('legs_gap'):.3f} hop={med('hop'):.3f} speed={med('over_speed'):.2f} range={med('over_range'):.3f}", flush=True)
            np.savez(OUT / f"{a.name}.npz", mean=es.m, C=es.C, sigma=es.s, best=z[np.argmax(s.min(1))])


if __name__ == "__main__":
    main()
