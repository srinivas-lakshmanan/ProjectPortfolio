"""Film the final policy: outputs/combo.mp4.

    .venv\\Scripts\\python video.py --run robust --before combo2

Each scene is one simulated attempt with a fixed random seed, shown at real speed. Marks at the bottom show whether each
strike landed, judged exactly as in evaluate.py.
"""

import argparse

import imageio_ffmpeg
import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw

import newton.viewer
from g1_combo import policy
from g1_combo.checks import OUT
from g1_combo.env import COMBOS, StrikeEnv
from g1_combo.sim import CONTROL_DT

FPS = round(1 / CONTROL_DT)
NAMES = {"jab": "Jab", "cross": "Cross", "switch_kick": "Switch kick", "rear_kick_head": "Head kick",
         "rear_kick_leg": "Leg kick"}
GOOD, BAD, WAIT = (70, 200, 120), (240, 90, 80), (120, 125, 135)
PUSH_AT = (0.5, 2.6, 4.4)  # s


def film(run, task, title, width, conditions=None, push=0.0, seconds=8.0, size=30):
    """Frames of one attempt, and whether it succeeded."""
    env = StrikeEnv(1, policy.saved_env_config(run, tasks=(task,), push_speed=0.0, start_anywhere=False, vary={}), visuals=True)
    if conditions:
        env.set_conditions({k: torch.full((1,), x, device=env.device) for k, x in conditions.items()})
    env.rng.manual_seed(3)
    obs, _ = env.reset()
    act = policy.load(env, policy.latest(run))
    v = newton.viewer.ViewerGL(width=width, height=720, headless=True)
    v.set_model(env.sim.model)
    v.set_camera(wp.vec3(0.3, -2.6 if width > 700 else -3.0, 1.0), -5.0, 90.0)
    order, frames, fell, pushed = COMBOS[task], [], False, -99
    mark = [None] * 4
    for i in range(round(seconds / CONTROL_DT)):
        if push and i in [round(t / CONTROL_DT) for t in PUSH_AT]:
            a = torch.tensor(2.4 * PUSH_AT.index(round(i * CONTROL_DT, 2)) + 1.0)
            env.push(torch.ones(1, device=env.device), (torch.stack([a.cos(), a.sin()]) * push).to(env.device)[None])
            pushed = i
        if not fell:
            obs, *_ = env.step(act(obs))
            fell = bool(env.last["fell"][0])
            r = env.last["record"]
            for j in range(4):
                if mark[j] is None and r["touched"][0, j]:
                    mark[j] = bool(r["landed"][0, j] and r["top_speed"][0, j] <= 1.0)
                if mark[j] is None and (fell or int(env.stage[0]) > j):
                    mark[j] = False
            if not fell:
                v.begin_frame(i * CONTROL_DT)
                v.log_state(env.sim.s0)
                v.end_frame()
                shot = v.get_frame().numpy()
        im = Image.fromarray(shot).convert("RGB")
        d = ImageDraw.Draw(im)
        d.text((24, 18), title, fill=(255, 255, 255), font_size=size)
        if i - pushed < 25:
            d.text((24, 26 + size), f"push {push} m/s", fill=(255, 210, 90), font_size=size - 6)
        if fell:
            d.text((24, 26 + size), "fell", fill=BAD, font_size=size - 6)
        slot = (width - 48) // 4
        for j, name in enumerate(order):
            x, colour = 24 + j * slot, WAIT if mark[j] is None else GOOD if mark[j] else BAD
            d.ellipse((x, 676, x + 14, 690), fill=colour)
            word = NAMES[name] + ("" if mark[j] is None else "  hit" if mark[j] else "  miss")
            d.text((x + 20, 671), word, fill=(255, 255, 255), font_size=20 if width > 700 else 15)
        frames.append(np.asarray(im))
    v.close()
    return frames, all(mark) and not fell


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--before", required=True, help="earlier run for the side-by-side scenes")
    p.add_argument("--quick", action="store_true", help="first scene only")
    a = p.parse_args()
    wp.config.quiet = True
    OUT.mkdir(exist_ok=True)
    path = OUT / "combo.mp4"
    out = imageio_ffmpeg.write_frames(str(path), (1280, 720), fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    out.send(None)

    def write(frames):
        for f in frames:
            out.send(np.ascontiguousarray(f))

    def alone(*args, **kw):
        frames, ok = film(a.run, *args, 1280, **kw)
        print("SCENE", args[1], "success" if ok else "fail")
        write(frames)

    def side_by_side(task, title, **kw):
        left, ok1 = film(a.before, task, f"Before: {title}", 640, size=22, **kw)
        right, ok2 = film(a.run, task, f"After: {title}", 640, size=22, **kw)
        print("SCENE", title, "before", ok1, "after", ok2)
        write([np.concatenate([x, y], 1) for x, y in zip(left, right)])

    alone("combo_head", "Jab, cross, switch kick, rear kick to the head")
    if not a.quick:
        alone("combo_leg", "Jab, cross, switch kick, rear kick to the leg")
        side_by_side("combo_head", "bag 10 cm farther", conditions={"bag_x": 0.10})
        side_by_side("combo_leg", "bag 10 cm closer", conditions={"bag_x": -0.10})
        side_by_side("combo_head", "pushed three times", push=0.9)
        alone("combo_leg", "Slippery floor, heavy bag, weak motors", conditions={"friction": 0.4, "bag_mass": 1.8, "motor": 0.8})
    out.close()
    print("wrote", path)


if __name__ == "__main__":
    main()
