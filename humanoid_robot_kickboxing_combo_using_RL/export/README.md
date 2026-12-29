# G1 kickboxing: physics scene and trained policy

A Unitree G1 humanoid (23 joints) throws jab, cross, left switch kick and right rear kick at a hanging heavy bag.
This folder holds the simulation scene as USD and the trained PPO controller, for use in another physics engine.
It does not depend on the project it came from.

## What is here
| File | What it is |
|---|---|
| `scene/kickboxing_scene.usda` | The physics: robot, bag, ground, joints, motors, colliders, materials. Readable text, no other files needed. |
| `spec.json` | The same physics as plain numbers in SI units and radians, plus control rates, joint order and starting pose. |
| `policy/policy.onnx` | The policy network: `observation` [batch, 168] -> `action` [batch, 23]. Input normalization is included. |
| `policy/policy_weights.npz` | The same network as raw arrays, if you would rather not use ONNX. |
| `policy/references/*.npz` | The motion each task follows, at 50 Hz. The policy only corrects these, so it cannot run without them. |
| `policy/test_vectors_combo_head.npz` | A recorded combo: simulator state, observation, action and joint targets at every step. |
| `controller.py` | The complete controller in NumPy: simulator state in, joint targets out. |
| `check_controller.py` | Replays the recording through `controller.py`. Needs no physics engine. |
| `example_newton.py` | The whole thing running in Newton, from these files only. A template for your engine. |
| `build_export.py` | How the folder was generated. It needs the original project; you can ignore it. |

The robot and bag appear as simple shapes (spheres, capsules, boxes): these are the actual collision shapes. The detailed meshes are left
out because the bag model's license (CGTrader Royalty Free) does not allow passing it on. They have no effect on the physics.

Tasks: `combo_head`, `combo_leg`, `jab`, `cross`, `switch_kick`, `rear_kick_head`, `rear_kick_leg`, `guard`.

## What your engine needs
- A floating-base articulated body with revolute joints, plus a ball joint to the world with damping (the bag).
- A PD motor on every joint, evaluated at each physics step: `torque = kp * (target - q) - kd * qd`, clamped to the torque limit.
- Joint armature (rotor inertia added to the joint). Some of the links are very light, so leaving it out changes the motion and may be unstable.
- Contact with friction between sphere, capsule, box and plane.
- To report whether the robot touched the bag.

Training ran physics at 200 Hz with the policy at 50 Hz, so each target is held for 4 physics steps.

## Suggested order
1. Run `python check_controller.py`. If you port the controller to another language, use the same recording to test it.
   Array layouts are commented in `observe()` in `controller.py`.
2. Load the scene and compare masses, limits and gains with `spec.json`.
3. Start in the guard pose and hold `guard_rad` as the joint targets with no policy. The robot should stay standing.
4. Run the `guard` task, then `jab`, then `combo_head`.

The loop is:

    c = KickboxingController("combo_head")
    while not c.finished:
        targets = c.step(state)       # the state dict is described at the top of controller.py
        # apply targets, advance physics by 0.02 s, read the new state

## Easy to get wrong
- **USD angles are degrees.** Drive stiffness and damping in the USD are per degree, as `UsdPhysics` defines them. `spec.json`
  has them per radian.
- **Joint order.** The policy uses the order in `spec.json`. Map by name; your importer may order joints differently.
- **Pelvis velocity** is that of the pelvis link's centre of mass, in the world frame, not of the link origin.
- **Quaternions** are xyzw here. USD stores the real part first.
- **No self-collision.** Robot parts must not collide with each other. The USD says so with a collision group.
- **Friction** between two surfaces is the larger of the two values. Averaging gives the same result for soles on the ground (0.8 each)
  and limbs on the bag (0.6 each); multiplying does not.
- **Attributes outside the USD standard.** `UsdPhysics` has no field for armature, ball-joint damping or contact stiffness. They are
  written as `newton:*` and, where one exists, `physxJoint:*` attributes. If your importer skips them, take the values from
  `spec.json`. The bag's damping (15 N m s/rad) is under `bag`.
- **Joint speed limits** were not enforced in training, only discouraged. The policy stays under them.
- **Contact stiffness and damping** are parameters of MuJoCo's soft contact model, not N/m. Treat them as a starting point:
  the bag is softer than the rest.

## Expected result
From `example_newton.py`, 16 attempts per task with the starting joint angles varied by up to 0.05 rad. Every strike landed and every robot
stayed standing, in all eight tasks.

| Strike in the combo | Speed into bag | Height |
|---|---|---|
| Jab | 5.2 m/s | 1.13 m |
| Cross | 6.7 m/s | 1.12 m |
| Switch kick | 8.2 m/s | 0.79 m |
| Rear kick, head | 8.8 m/s | 1.12 m |
| Rear kick, leg | 6.2 m/s | 0.43 m |

A strike lands if the first part to touch the bag is the intended limb, within 10 cm of the target height, moving into the bag at
over 1 m/s, with no joint over its speed limit beforehand.

Your engine will not match the recording step by step: contacts differ between solvers and small differences grow. Judge
by whether strikes land and the robot stays up. The policy was trained with floor friction 0.4-1.2, robot mass +-15%, bag mass
60-180%, motor strength 80-110% and the bag moved up to 11 cm, so it has some room for differences. It has only been tested in Newton with the MuJoCo
solver.

## Requirements
`controller.py` needs NumPy. `check_controller.py --onnx` also needs `onnxruntime` or `onnx`. `example_newton.py` needs `newton==1.9.0` with
its MuJoCo solver, `warp-lang` and `usd-core`.

## Third-party assets
The G1 robot (its masses and joints in the scene and `spec.json`) derives from Unitree
Robotics' robot description, BSD 3-Clause: see `LICENSE-Unitree-G1.txt`, and keep that file with any copy. It was converted, with
merged links and added colliders. The license covers the robot model only, not the code.
