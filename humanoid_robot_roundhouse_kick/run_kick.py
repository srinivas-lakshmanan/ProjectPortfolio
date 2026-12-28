"""Run the H1 roundhouse kick.

    python run_kick.py                 interactive viewer
    python run_kick.py --save          write outputs/kick.gif, kick_strip.png and report.json
    python run_kick.py --assist 1      add the pelvis support force (training wheels)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from h1_kick import motion, robot
from h1_kick.sim import CONTROL_DT, Rollout

OUT = Path(__file__).resolve().parent / "outputs"


def load(name):
    c = np.load(OUT / f"{name}.npz")
    return c["mean"]


def prepare(sim, z, assist):
    lim = sim.model.joint_limit_lower.numpy()[6:25], sim.model.joint_limit_upper.numpy()[6:25]
    knots, times, gains, base = motion.decode(z, lim)
    sim.reset(knots, times, gains, base, assist)
    return times[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--motion", default="kick", help="checkpoint name in outputs/, or 'initial'")
    p.add_argument("--assist", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=6.0)
    p.add_argument("--bag-mass", type=float, default=30.0)
    p.add_argument("--save", action="store_true")
    p.add_argument("--tag", default="kick", help="file name prefix for --save")
    a = p.parse_args()
    wp.config.quiet = True

    z = np.zeros(motion.DIM) if a.motion == "initial" else load(a.motion)
    sim = Rollout(1, a.duration, robot.BagConfig(mass=a.bag_mass), visuals=True)
    times = prepare(sim, z, a.assist)
    size = (960, 720) if a.save else (1600, 900)
    v = newton.viewer.ViewerGL(width=size[0], height=size[1], headless=a.save)
    v.set_model(sim.model)
    v.set_camera(wp.vec3(0.3, -3.6, 1.5), -9.0, 90.0)

    def draw(t):
        v.begin_frame(t)
        v.log_state(sim.s0)
        v.end_frame()

    if not a.save:
        i = 0
        while v.is_running():
            if v.should_step() if hasattr(v, "should_step") else not v.is_paused():
                if i >= sim.steps:  # loop the kick
                    prepare(sim, z, a.assist)
                    i = 0
                sim.step()
                i += 1
            draw(i * CONTROL_DT)
        return

    from PIL import Image, ImageDraw

    frames, stamps = [], []
    for i in range(sim.steps):
        sim.step()
        if i % 4 == 0:  # 25 fps
            draw(i * CONTROL_DT)
            frames.append(Image.fromarray(v.get_frame().numpy()))
            stamps.append(i * CONTROL_DT)
    m = {k: np.asarray(x[0]).tolist() for k, x in sim.metrics().items()}
    label = "ASSISTED (pelvis support force on)" if a.assist > 0 else "free-standing, no external support"
    for f, t in zip(frames, stamps):
        ImageDraw.Draw(f).text((12, 10), f"t = {t:.2f} s   {label}", fill=(255, 255, 255), font_size=22)
    small = [f.resize((640, 480)) for f in frames]
    small[0].save(OUT / f"{a.tag}.gif", save_all=True, append_images=small[1:], duration=40, loop=0)
    marks = [0.0, times[1], times[2], times[3], m["hit_t"] if m["hit_t"] < 1e3 else times[4], times[5], times[6], a.duration]
    strip = Image.new("RGB", (4 * 480, 2 * 360))
    for k, t in enumerate(marks):
        f = frames[int(np.argmin(np.abs(np.array(stamps) - t)))].resize((480, 360))
        strip.paste(f, (480 * (k % 4), 360 * (k // 4)))
    strip.save(OUT / f"{a.tag}_strip.png")
    m["assist"], m["bag_mass"], m["knot_times"] = a.assist, a.bag_mass, times.tolist()
    (OUT / f"{a.tag}_report.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
