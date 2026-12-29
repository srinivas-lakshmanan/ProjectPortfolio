"""View the base scene.

    python run_scene.py                       guard stance in the interactive viewer
    python run_scene.py --strike right_shin   fly one striking surface into the bag (collider test)
    python run_scene.py --save                write outputs/scene.png instead of opening a window
"""

import argparse
from pathlib import Path

import numpy as np
import warp as wp

import newton.viewer
from g1_combo import robot
from g1_combo.checks import PROBE_SPEED, probe_pose
from g1_combo.sim import CONTROL_DT, Sim

OUT = Path(__file__).resolve().parent / "outputs"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strike", choices=robot.STRIKERS)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    wp.config.quiet = True
    sim = Sim(1, visuals=True)

    def restart():
        qd = np.zeros(29)
        qd[0] = PROBE_SPEED
        sim.reset(probe_pose(a.strike, sim.bag), qd) if a.strike else sim.reset()

    restart()
    v = newton.viewer.ViewerGL(width=960 if a.save else 1600, height=720 if a.save else 900, headless=a.save)
    v.set_model(sim.model)
    v.set_camera(wp.vec3(0.35, -2.6, 1.25), -8.0, 90.0)

    def draw(t):
        v.begin_frame(t)
        v.log_state(sim.s0)
        v.end_frame()

    if a.save:
        from PIL import Image

        for _ in range(3 if a.strike else 50):
            sim.step()
        draw(0.0)
        OUT.mkdir(exist_ok=True)
        path = OUT / (f"scene_{a.strike}.png" if a.strike else "scene.png")
        Image.fromarray(v.get_frame().numpy()).save(path)
        print("wrote", path)
        return
    i = 0
    while v.is_running():
        if not v.is_paused():
            if a.strike and i * CONTROL_DT > 3.0:
                restart()
                i = 0
            sim.step()
            i += 1
        draw(i * CONTROL_DT)


if __name__ == "__main__":
    main()
