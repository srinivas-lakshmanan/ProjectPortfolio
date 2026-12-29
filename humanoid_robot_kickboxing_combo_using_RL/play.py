"""Watch a trained policy in physics.

    .venv\\Scripts\\python play.py --run guard                 # viewer, with a push every two seconds
    .venv\\Scripts\\python play.py --run guard --save          # outputs/policy_guard.gif
"""

import argparse

import torch
import warp as wp

import newton.viewer
from g1_combo import policy
from g1_combo.checks import OUT
from g1_combo.env import COMBOS, TASKS, StrikeEnv
from g1_combo.sim import CONTROL_DT


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--task", choices=(*TASKS, *COMBOS), default="guard")
    p.add_argument("--push", type=float, default=0.8, help="push size [m/s], every two seconds")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    wp.config.quiet = True
    env = StrikeEnv(1, policy.saved_env_config(a.run, tasks=(a.task,), push_speed=0.0, start_anywhere=False, vary={}), visuals=True)
    act = policy.load(env, policy.latest(a.run))
    v = newton.viewer.ViewerGL(width=640 if a.save else 1600, height=640 if a.save else 900, headless=a.save)
    v.set_model(env.sim.model)
    v.set_camera(wp.vec3(0.3, -2.4, 1.0), -6.0, 90.0)
    obs, i, frames, pushed = env.obs, 0, [], -99
    while (i < env.max_episode_length - 1) if a.save else v.is_running():
        if a.save or not v.is_paused():
            if a.push and i % 100 == 50:
                angle = torch.tensor(2.4 * (i // 100) + 1.0)
                env.push(torch.ones(1, device=env.device), (torch.stack([angle.cos(), angle.sin()]) * a.push).to(env.device)[None])
                pushed = i
            obs, *_ = env.step(act(obs))
            i += 1
        v.begin_frame(i * CONTROL_DT)
        v.log_state(env.sim.s0)
        v.end_frame()
        if a.save and i % 2 == 0:
            from PIL import Image, ImageDraw

            im = Image.fromarray(v.get_frame().numpy()).resize((400, 400))
            label = f"{i * CONTROL_DT:.1f} s" + (f"   push {a.push} m/s" if i - pushed < 20 else "")
            ImageDraw.Draw(im).text((8, 6), label, fill=(255, 255, 255), font_size=18)
            frames.append(im)
    if a.save:
        OUT.mkdir(exist_ok=True)
        path = OUT / f"policy_{a.run}{'' if a.task == 'guard' else '_' + a.task}.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
        print("wrote", path)


if __name__ == "__main__":
    main()
