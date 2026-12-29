# H1 right roundhouse kick on a heavy bag (Newton)

    python run_kick.py                      # interactive viewer, loops the kick
    python run_kick.py --save               # outputs/kick.gif, kick_strip.png, kick_report.json
    python -m h1_kick.evaluate              # robustness trials, plots, kick_eval.json
    python -m pytest tests -q

The robot is free-standing: only its 19 joint motors act on it. `--assist 1` adds a pelvis
support force for comparison and labels the output as assisted.

## How it works
- `h1_kick/robot.py`: loads `H1/h1.usd` and `heavy_bag.usd` and adds what they lack.
- `h1_kick/motion.py`: eight keyframes, their timing, and the parameters being optimized.
- `h1_kick/sim.py`: thousands of robots in parallel; 100 Hz controller, 200 Hz physics (MuJoCo-Warp solver).
- `h1_kick/optimize.py`: CMA-ES over poses, timing, balance gains and start position.
- `h1_kick/evaluate.py`: success criteria and checks.

## Assumptions not in the source files
| Item | Value |
|---|---|
| Bag scale / mass | 2.2x (about 1.1 m x 34 cm) / 30 kg |
| Bag motion | rigid pendulum from the chain top, 3 N m s/rad damping |
| Joint armature | 0.1 kg m^2 |
| PD gains | see `GAINS` in `robot.py` |
| Friction | 0.8 feet/floor, 0.6 kicking leg/bag |
| Right shin | capsule collider, 5 cm radius |

The bag's texture files are missing from the asset, so it is drawn in plain colors.
The motion was optimized for one bag position and start stance; it does not aim.

## Re-optimizing
    python -m h1_kick.optimize --name new --init kick --gens 200 --sigma 0.12 --duration 4.5
    python run_kick.py --motion new

## Third-party assets
The H1 robot model in `H1/` derives from Unitree Robotics' robot description, BSD 3-Clause: see `H1/LICENSE`.
That license covers the robot model only, not the heavy bag or the code in this project.

### Heavy bag: download it yourself
The bag model is not included, because its license (CGTrader Royalty Free) does not allow sharing the file. Before running
anything, download it from
https://www.cgtrader.com/free-3d-models/sports/equipment/boxing-punching-bag-with-wall-mount-game-ready
and save it as `heavy_bag.usd` in this folder. The code expects the meshes `/low/bag`, `/low/strips`, `/low/chain` and `/low/stand`.
CGTrader's terms for free downloads also restrict use for machine learning (section 19.2): check them before training.
