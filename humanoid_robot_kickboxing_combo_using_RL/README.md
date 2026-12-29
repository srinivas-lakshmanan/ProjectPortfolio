# G1 striking combo on a heavy bag (Newton)

Goal: train a Unitree G1 with reinforcement learning to throw a jab, cross, left switch kick to the body, and
right rear-leg roundhouse to the head or leg. Simulation only.

**Status:** all six phases are done. One policy, `runs/robust`, throws both combos and every strike on its own.
Watch `outputs/combo.mp4`.

Combo: jab, cross, switch kick to the body, then a rear kick to the head or leg. Success means all four strikes land and
the robot is still standing 3 s later.

| Combo success, both endings together | Single strikes only (`strikes4`) | + combo practice (`combo2`) | + varied conditions (`robust`) |
|---|---|---|---|
| Normal conditions (2000 trials) | 35% | 100% | 100% |
| Everything varied at once (3000 trials) | 34% | 91% | 99.6% |
| Bag 10 cm closer or farther (240 trials) | 0% | 0% | 100% |
| Three 0.6 m/s pushes (120 trials) | 21% | 83% | 96% |
| Three 0.9 m/s pushes (120 trials) | 9% | 47% | 67% |

"Everything varied" draws floor friction 0.5-1.1, robot mass +-10%, bag mass 70-150%, motor strength 85-110%, bag shift
+-5 cm each way, and three pushes up to 0.5 m/s. One at a time, `robust` also scores 100% (120 trials each) at friction
0.3, robot mass +-20%, bag mass 50-200% and motor strength 70%. See `outputs/plot_robustness.png` and
`outputs/plot_progress.png`.

| Strike in the combo, normal conditions | Lands | Speed into bag | Height | Peak force |
|---|---|---|---|---|
| Jab | 100% | 5.2 m/s | 1.13 m | 1290 N |
| Cross | 100% | 6.8 m/s | 1.13 m | 2260 N |
| Switch kick, body | 100% | 8.1 m/s | 0.79 m | 2810 N |
| Rear kick, head | 100% | 8.8 m/s | 1.12 m | 1610 N |
| Rear kick, leg | 100% | 6.2 m/s | 0.43 m | 2740 N |

A strike lands if its first touch of the bag is the intended limb, within 10 cm of the target height, with no joint over
its speed limit before the hit. Normal-condition trials vary only the starting pose slightly. Each strike on its own also
scores 100%. In the guard, 100% stay standing after sudden 0.9 m/s pushes and 98% after 1.2 m/s.

Physics is Newton (MuJoCo solver); learning is PPO from `rsl_rl` on PyTorch. Set up once with:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Then, using `.venv\Scripts\python` for every command:

    python run_scene.py                       # guard stance in the viewer
    python run_scene.py --strike right_shin   # collider test: fly one striking surface into the bag
    python run_scene.py --save                # outputs/scene.png
    python -m g1_combo.checks                 # physics checks -> outputs/scene_checks.json
    python -m g1_combo.checks --bench 4096    # throughput
    python run_motion.py combo_head           # play a reference motion (animation, no physics)
    python run_motion.py all --save           # GIFs and pose strips in outputs/
    python -m g1_combo.motions                # rebuild references/*.npz
    python -m g1_combo.motion_checks          # outputs/motion_checks.json
    python train.py --run guard --tasks guard # train; checkpoints and logs in runs/<run>/
    python evaluate.py --run guard            # push recovery, compared with no policy
    python play.py --run guard                # watch the policy in physics
    python evaluate.py --run robust --task combo_head     # or combo_leg, jab, cross, ...
    python play.py --run robust --task combo_head --push 0
    python robustness.py --run robust --task combo_head   # and combo_leg; -> outputs/robustness_*.json
    python plots.py --first strikes4 --before combo2 --after robust
    python video.py --run robust --before combo2          # outputs/combo.mp4
    python -m pytest tests -q

## Architecture
![Architecture: USD files and key poses feed the Newton simulation, a neural network corrects the reference motion 50 times a second, and PPO trains it](docs/architecture.svg)

Solid arrows run whenever the robot moves. Dashed orange arrows run only in training, which also uses a second network
(the critic, not shown) to judge how well things are going.

## Layout
- `g1_combo/robot.py`: loads the G1, locks the fingers into fists, sets motor gains, adds colliders.
- `g1_combo/bag.py`: gives the bag mesh mass, a swing pivot and a collider (copied from `robot_kicking`).
- `g1_combo/stance.py`: guard pose and the leg inverse-kinematics solver.
- `g1_combo/sim.py`: parallel worlds, 50 Hz control, 200 Hz physics, contact force per robot part, per-world conditions.
- `g1_combo/checks.py`: Phase 1 acceptance checks.
- `g1_combo/ik.py`: whole-body inverse kinematics for a batch of poses.
- `g1_combo/motions.py`: key poses for every strike, and how they become smooth motions.
- `g1_combo/motion_checks.py`: reach, limits, self-collision, torque and balance checks.
- `g1_combo/env.py`: observations, rewards, falls, resets and pushes, for the guard, all five strikes and the combos.
- `g1_combo/policy.py`: PPO settings and checkpoint loading. Actor and critic are MLPs (512, 256, 128).

The policy outputs a correction (0.25 rad per unit) to the reference pose at 50 Hz. It observes the exact simulator
state, including the bag, so it is not meant for a real robot.

`references/*.npz` hold `q` at 200 Hz: pelvis position, quaternion (xyzw), then 23 joints in simulation order, plus
which feet are planted. To retune a strike, edit its key poses in `motions.py`.

## How the policy was trained
Each run starts from the previous one's weights and keeps the earlier tasks in the mix:
`guard` -> `jab` -> `cross` -> `leg` -> `leg2` -> `switch` -> `strikes2` -> `strikes3` -> `strikes4` -> `combo` -> `combo2` -> `robust`.
Listing a task twice in `--tasks` gives it twice the practice. The last run was:

    python train.py --run robust --from-run combo2 --iterations 900 --push 0.9 --explore 0.4 --vary --tasks guard guard guard jab cross rear_kick_leg switch_kick rear_kick_head combo_head combo_head combo_head combo_leg combo_leg combo_leg

`--vary` gives every parallel world its own friction, masses, motor strength and bag position (`VARIATION` in `env.py`),
a little wider than the "everything varied" test.

The policy sees a combo as four strikes in a row, each with the same inputs as when thrown alone. So `strikes4` could
already do 30-40% of combos; it failed mostly because the bag swung back into the kicking thigh.

Rewards and the head kick's wind-up changed along the way, so retraining from scratch will not reproduce these exact
weights. `leg` (knee over its speed limit) and `strikes`, `strikes2` (head kick fails) are kept only as a record.

## Changes made in code (both USD files are unmodified)
| Item | Value | Why |
|---|---|---|
| Gravity | 9.81 m/s^2 | `g1_minimal.usd` sets it to 0 |
| Joint stiffness, damping, armature | `DRIVES` in `robot.py` | USD stiffness imports as ~5700 N m/rad |
| Fingers | locked in a fist | 0.7 N m motors, not needed for striking |
| Fist, forearm, shin, instep, thigh, head, pelvis | primitive colliders | the USD only has feet and torso |
| Bag | 2.2x scale, 30 kg, bottom at 0.25 m, 15 N m s/rad swing damping | the USD is a mesh with no physics |

## Known limits
- The reference motions are poses, not physics. Replayed without balance control, no strike lands and the
  robot always falls. The kicks ask more of the standing leg than its motors can give (`motion_checks.json`),
  so training must be free to deviate from them.
- The robot does not collide with itself, so a limb can pass through its own body. Training penalizes overlap.
- Joint speed limits are not enforced by the solver. Training penalizes exceeding 90% of them, and a strike
  above 95% earns no bonus.
- Strong pushes in the middle of a combo are the main remaining weakness: at 0.9 m/s a third of combos lose a strike or fall.
- Armatures, bag mass, damping and contact softness are estimates, not measurements.


## Third-party assets
The G1 robot model in `G1_23dof/` derives from Unitree Robotics' robot description, BSD 3-Clause: see `G1_23dof/LICENSE`.
That license covers the robot model only, not the heavy bag or the code in this project.

### Heavy bag: download it yourself
The bag model is not included, because its license (CGTrader Royalty Free) does not allow sharing the file. Before running
anything, download it from
https://www.cgtrader.com/free-3d-models/sports/equipment/boxing-punching-bag-with-wall-mount-game-ready
and save it as `heavy_bag.usd` in this folder. The code expects the meshes `/low/bag`, `/low/strips`, `/low/chain` and `/low/stand`.
CGTrader's terms for free downloads also restrict use for machine learning (section 19.2): check them before training.
