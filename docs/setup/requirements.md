# requirements.txt

Pinned dependencies (frozen from the working `.venv`).

## Key pins
| Package | Version | Role |
| --- | --- | --- |
| `jax`, `jaxlib` | 0.10.2 | GPU array / autodiff |
| `jax-cuda12-plugin/pjrt` | 0.10.2 | bundled CUDA 12 libs (no system CUDA) |
| `mujoco`, `mujoco-mjx` | 3.10.0 | physics (CPU + GPU/JAX) |
| `playground` | 0.2.0 | MuJoCo Playground envs/configs |
| `brax` | 0.14.2 | PPO trainer |
| `flax` / `optax` | 0.12.7 / 0.2.8 | NN + optimizer |
| `mediapy` | 1.2.7 | video writing |
| `ml-collections` | 1.1.0 | config dicts |
| `tensorboard` | 2.21.0 | logging |

## Recreate
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Notes
- brax 0.14.2 on jax 0.10.2 needs the [_jax_compat.py](../scripts/jax_compat.md) shim.
- `warp-lang` is present but the envs default to `impl='jax'`; `mujoco_warp` is **not** installed.
