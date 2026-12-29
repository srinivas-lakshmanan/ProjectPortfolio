"""Play the reference motions. This is animation, not physics: the bag does not react.

    python run_motion.py jab                 loop one motion in the viewer
    python run_motion.py combo_head          names: jab cross switch_kick rear_kick_head rear_kick_leg combo_head combo_leg
    python run_motion.py all --save          write outputs/motion_<name>.gif and _strip.png
"""

import argparse

import numpy as np
import warp as wp

import newton
import newton.viewer
from g1_combo import ik, motions
from g1_combo.checks import OUT
from g1_combo.motions import RATE
from g1_combo.sim import Sim


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("--save", action="store_true")
    p.add_argument("--speed", type=float, default=0.5, help="playback speed in the viewer")
    p.add_argument("--view", choices=("side", "front"), default="side")
    a = p.parse_args()
    wp.config.quiet = True
    clips = motions.all_motions()
    names = [*clips, "combo_head", "combo_leg"]
    chosen = names if a.name == "all" else [a.name]
    if set(chosen) - set(names):
        p.error(f"unknown motion {a.name}; choose from {', '.join(names)}")
    sim = Sim(1, visuals=True)
    v = newton.viewer.ViewerGL(width=640 if a.save else 1600, height=640 if a.save else 900, headless=a.save)
    v.set_model(sim.model)
    if a.view == "side":
        v.set_camera(wp.vec3(0.3, -2.4, 1.0), -6.0, 90.0)
    else:
        v.set_camera(wp.vec3(-1.6, -1.9, 1.3), -12.0, 45.0)

    def show(pose, t):
        q = sim.s0.joint_q.numpy()
        q[:30] = pose
        sim.s0.joint_q.assign(q)
        newton.eval_fk(sim.model, sim.s0.joint_q, sim.s0.joint_qd, sim.s0)
        v.begin_frame(t)
        v.log_state(sim.s0)
        v.end_frame()

    def frames(name):
        q = motions.combo(clips, name.split("_")[1])["q"] if name.startswith("combo") else clips[name].q
        return ik.body().to_sim(q)

    if not a.save:
        q, i = frames(chosen[0]), 0.0
        while v.is_running():
            show(q[int(i) % len(q)], i / RATE)
            if not v.is_paused():
                i += a.speed * RATE / 60
        return

    from PIL import Image, ImageDraw

    def shot(pose, t, label):
        show(pose, t)
        im = Image.fromarray(v.get_frame().numpy()).resize((400, 400))
        ImageDraw.Draw(im).text((8, 6), label, fill=(255, 255, 255), font_size=18)
        return im

    OUT.mkdir(exist_ok=True)
    for name in chosen:
        q = frames(name)
        gif = [shot(q[i], i / RATE, f"{name}  {i / RATE:.2f} s") for i in range(0, len(q), RATE // 25)]
        gif[0].save(OUT / f"motion_{name}.gif", save_all=True, append_images=gif[1:], duration=80, loop=0)
        if name in clips:
            times = clips[name].keys[:-1]
            strip = Image.new("RGB", (400 * min(len(times), 5), 400 * -(-len(times) // 5)))
            for n, t in enumerate(times):
                strip.paste(shot(q[round(t * RATE)], t, f"{t:.2f} s"), (400 * (n % 5), 400 * (n // 5)))
            strip.save(OUT / f"motion_{name}_strip.png")
        print("wrote", name)


if __name__ == "__main__":
    main()
