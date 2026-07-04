# Making the RoboStriker simulation interactive — roadmap

The training pipeline's feedback loop was entirely offline: `train_football.py` →
checkpoint → `render_policy.py` → watch an MP4. Nothing let a human touch the
running simulation, and the football policy takes no runtime commands (it is
fully autonomous ball-chasing). This document collects the options and tools for
making the simulation interactive, ordered by leverage. Everything below runs on
the 8 GB laptop setup.

Implementation status and design decisions live in
[interactivity-plan.md](interactivity-plan.md).

## 1. Live interactive viewer (the core upgrade)

The `mujoco` package ships an interactive viewer (`mujoco.viewer.launch_passive`).
`scripts/play_football.py` loads a checkpoint exactly like `render_policy.py`
does, then steps the environment live in a window instead of writing video.
What this gives us:

- **Mouse perturbations** — Ctrl + right-drag applies real forces to any body.
  Shove the robot mid-dribble, drag the ball away, and watch the policy recover.
  This is a *live demonstration of Gap 1* (push disturbances / domain
  randomization) rather than a claim in a paper.
- Pause, slow motion, free camera, contact-force and joint visualization toggles.
- Hotkeys: reset, teleport the ball, shove the robot, load scenario presets.

Design note: v1 keeps the **MJX environment in the loop** (the policy sees the
exact training observation pipeline — noise, action-delay buffer, sensor
addressing) and uses the C MuJoCo `MjData` only as a display mirror for the
viewer. A pure CPU-MuJoCo play mode (policy trained in MJX, played in C MuJoCo)
is a cheap sim-to-sim transfer experiment — a publishable robustness data point
that fits the reality-gap narrative — and is planned as a follow-up.

## 2. Teleoperation (keyboard / gamepad)

The locomotion policy (MuJoCo Playground's joystick env) is command-conditioned
on (vx, vy, yaw-rate) — wiring WASD / a gamepad to the command vector gives a
drivable Go2 in the viewer (`scripts/play_locomotion.py`). Two payoffs:

- Great live demo for WSO2 stakeholders.
- The identical teleop code later drives the real robot through
  `unitree_sdk2py`, so it doubles as the first hardware smoke test in Phase III.

For the football env itself, human-in-the-loop adversaries are possible: a
keyboard-driven ball or opponent. The `scenes/humanoid_go2/` combined scene (a
humanoid sharing the world with the Go2) is a natural human-controlled
obstacle/goalkeeper if taken further.

## 3. Unitree's official simulator for the SDK bridge

[`unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) is
Unitree's own MuJoCo sim. Its key property: it exposes the **same DDS interface
as the physical Go2**, so code written against `unitree_sdk2py` drives the
simulator and the real robot identically, and it has built-in gamepad support.
The Phase III ROS2↔SDK bridge can be developed and fully tested against it with
zero hardware time. For a sim-to-real project this is probably the
highest-leverage external tool available.

## 4. Scenario harness — interactivity for research, not just demos

The proposal calls out that "binary success rate doesn't reveal where or why a
policy fails." A scenario system addresses that: YAML files defining initial
ball/robot poses and ball velocity — loadable from the viewer with a keypress or
from a CLI for batch evaluation (`scripts/eval_scenarios.py`). Failures become
named, replayable and comparable across checkpoints, which is exactly the
fine-grained failure metric the problem statement asks for.

## 5. Live telemetry

[rerun.io](https://rerun.io) (`pip install rerun-sdk`) logs time-series (reward
terms, ball velocity, joint torques, contacts) alongside the 3D scene with a
scrubbable timeline — much better for debugging reward hacking than staring at
videos. Later, **Foxglove Studio** does the same job over ROS2 on the real
robot, so the team learns one workflow that spans sim and hardware.

## 6. Stretch: browser demo

For maximum WSO2 wow-factor: export the policy MLP to ONNX and run it with
`onnxruntime-web` + `mujoco_wasm` so anyone can drag the robot around in a
webpage, no install. Moderate effort — only worth doing after 1–4 exist.

## Proposal correction

The proposal PDF says the environment is built in **NVIDIA Isaac Gym**, but the
repo (correctly) uses **MuJoCo Playground / MJX** — Isaac Gym is deprecated
upstream in favor of Isaac Lab, which won't fit an 8 GB laptop anyway. Update
the proposal text before submission; MJX is the more defensible choice and
Playground has published Go2 sim-to-real transfer results to cite.

## Recommended order

1. Interactive viewer with perturbations (§1)
2. Scenario harness (§4)
3. Gamepad/keyboard teleop (§2)
4. `unitree_mujoco` SDK-in-the-loop (§3)
5. Telemetry and browser demo as polish (§5, §6)
