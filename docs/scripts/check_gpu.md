# scripts/check_gpu.py

Confirm JAX + MuJoCo see the GPU.

**Usage:** `python scripts/check_gpu.py`

## Prints
- jax / mujoco versions, `jax.default_backend()`, `jax.devices()`.

## Exit code
| Code | Meaning |
| --- | --- |
| 0 | GPU visible to JAX ✅ |
| 1 | CPU-only (checks `nvidia-smi`, `jax[cuda12]` install) |
