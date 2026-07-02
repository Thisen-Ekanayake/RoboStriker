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

## Next steps (RoboStriker research)
The built-in Unitree envs here are **Go1** based (`Go1JoystickFlatTerrain`, `Go1JoystickRoughTerrain`,
`Go1Getup`, ...). The **Go2** model ships in Menagerie as `unitree_go2`. The follow-up work is to build
the custom **Go2 + ball + goals football environment** from the proposal — domain randomisation across
friction/mass/motor-strength/pushes/ball-contact, latency-history observations, energy-penalising and
hierarchical rewards, and the kick primitive — reusing this locomotion pipeline as the base.
