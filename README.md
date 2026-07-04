# RoboStriker — MuJoCo (MJX) simulation environment

Local GPU RL setup for the **RoboStriker** project (Sim-to-Real quadrupedal football on the
Unitree Go2 Edu). We use **[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)** — DeepMind's JAX/MJX physics + RL stack with ready-made Unitree quadruped locomotion
environments and demonstrated sim-to-real transfer, which scales down to 8 GB by lowering the
number of parallel environments.

## What's installed
- `jax[cuda12]` — GPU array/autodiff (bundles its own CUDA 12 libs; system CUDA not required)
- `mujoco`, `mujoco-mjx` — physics (CPU + GPU/JAX). Includes the MuJoCo Menagerie models (`unitree_go1`, `unitree_go2`)
- `playground` (MuJoCo Playground) — Unitree locomotion envs + configs
- `brax` — PPO trainer · `mediapy` — video · `tensorboard`

Everything lives in the uv virtualenv `.venv/`. Exact versions are pinned in `requirements.txt`.

## Usage

```bash
source env.sh                       # activate venv + set GPU/render env vars

python scripts/check_gpu.py         # 1. confirm JAX sees the RTX 4060
python scripts/smoke_test.py        # 2. load a Go1 env and step it
python scripts/train_locomotion.py --quick   # 3. short end-to-end PPO run (+ checkpoint + eval.mp4)
```

Full-ish training run:

```bash
python scripts/train_locomotion.py --num-envs 2048        # ~fits 8 GB
python scripts/train_locomotion.py --num-envs 4096        # faster, more VRAM
```

Artifacts (checkpoint `params`, `config.json`, `eval.mp4`) are written to `runs/<env>-<timestamp>/`.

## 8 GB VRAM notes
- `env.sh` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` (on-demand allocation) — the robust default
  on a laptop GPU shared with the desktop; it avoids `CUDA_ERROR_OUT_OF_MEMORY` at startup. For
  steadier throughput you can instead preallocate a capped fraction (see comments in `env.sh`).
- Measured usage: the `--quick` Go1 run with `num_envs=1024` peaked at **< 1 GB VRAM**, so there is
  plenty of headroom — scale `--num-envs` up to 2048/4096 (and beyond) for real training.
- `--num-envs` must be a power of two (**1024 / 2048 / 4096**) so it divides the config's
  `batch_size * num_minibatches`.
- Rendering uses headless EGL (`MUJOCO_GL=egl`). No X server needed.
- Watch VRAM in another terminal: `watch -n1 nvidia-smi`.

## Compatibility notes (why the scripts set two things)
This uses the newest MuJoCo 3.10 / JAX 0.10 stack, which needed two small accommodations:
1. **MJX backend = `jax`.** Playground's Go1 config defaults to `impl='warp'`, which requires the
   separate `mujoco_warp` package (not installed). The scripts force the classic pure-JAX MJX
   backend (`--impl jax`), which is well-tested and fast enough here. To use the faster Warp backend
   later: `uv pip install mujoco-warp` then run with `--impl warp`.
2. **brax ↔ jax shim.** brax 0.14.2 (latest) still calls `jax.device_put_replicated`, removed in
   jax ≥ 0.8. `scripts/_jax_compat.py` re-supplies that one helper (jax.pmap still works), so we keep
   the CUDA-matched jax stack instead of downgrading. `train_locomotion.py` imports it automatically.

## Recreate the environment
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## RoboStriker football env (`Go2Football`)
The custom football task from the proposal is implemented in the **`robostriker/`** package: a Unitree
**Go2 Edu + football + two goals** MJX environment that the Go2 must dribble the ball into the +x goal.
It is registered into MuJoCo Playground's registry as **`Go2Football`**.

```bash
source env.sh
python scripts/smoke_test_football.py            # build the Go2+ball+goals model and step it
python scripts/train_football.py --quick         # short end-to-end PPO run (+ checkpoint + eval.mp4)
python scripts/train_football.py --num-envs 4096 # fuller run (drop to 2048/1024 for less VRAM)
```

What the env implements (each maps to a gap in the proposal):

| Proposal item | Where |
| --- | --- |
| Go2 Edu + ball + 2 goals | `robostriker/xmls/go2_mjx_feetonly.xml`, `scene_football.xml` (feet-only collisions; ball collides with floor + feet) |
| **Gap 1** domain randomisation — floor μ∈[0.3,1.2], mass ±15 %, motor strength ±10 %, ball contact | `robostriker/randomize.py` (wired into PPO via `randomization_fn`) |
| + external push disturbances every 2–5 s | in-env impulse in `football.py:_maybe_push` |
| **Gap 2** actuator latency — 1–3-step control-delay buffer @ 50 Hz + action history in obs | `football.py` (`action_buffer`, `last_act`/`last_last_act`) |
| **Gap 3** energy efficiency — `energy = Σ τ²·\|q̇\|` reward term | `football.py:_cost_energy` |
| **Gap 4** ball contact physics — randomised restitution / friction / `solref` | `randomize.py` (carpet vs. tile) |
| **Gap 5** reward-hacking prevention — hierarchical reward + fall/height termination | `football.py:_get_reward`, `_get_termination` |
| directed kicking | `ball_vel_to_goal` + `alignment` + `goal_scored` rewards |

The policy is an asymmetric actor-critic (brax PPO): the actor sees the noisy `state` (65-d, proprioception
+ ball/goal features + action history); the critic sees the `privileged_state` (144-d, true velocities, full
ball state, contacts, latency). Config in `robostriker/config.py`.

## Interactive tools
The offline train → mp4 loop is complemented by live, human-in-the-loop tools
(see [docs/interactivity.md](docs/interactivity.md) for the roadmap and
[docs/interactivity-plan.md](docs/interactivity-plan.md) for design decisions):

```bash
source env.sh
python scripts/play_football.py        # trained policy live in the MuJoCo viewer:
                                       #   Ctrl+right-drag the robot/ball, R reset,
                                       #   B random ball, P shove robot, 1-9 scenarios
python scripts/play_locomotion.py      # WASD-drive the joystick locomotion policy
python scripts/eval_scenarios.py       # batch-evaluate scenarios/*.yaml -> table + JSON
```

Scenario presets (initial robot/ball placements — kickoff, breakaway,
own-goal-danger, ...) are team-editable YAML in `scenarios/`. All three
scripts take `--headless` / standard `--run` flags; the play scripts keep the
MJX env in the loop so the policy sees the exact training observation
pipeline, and mouse-drag forces from the GUI are fed back into the physics.

### Not built here (deployment-side, out of scope for the sim env)
Perception (YOLOv8/SLAM), the ROS2↔SDK bridge, and the real-robot kick sub-policy from the proposal's
Phases II–III are hardware/deployment work, not part of this simulation environment. The `Go2Football`
reward already induces kicking; a dedicated learned kick primitive can be layered on later.
