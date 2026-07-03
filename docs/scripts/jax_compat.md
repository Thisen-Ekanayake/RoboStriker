# scripts/_jax_compat.py

Shim so brax 0.14.2 runs on jax ≥ 0.8 without downgrading the CUDA-matched stack.

**Import before brax training:** `import _jax_compat`

## Problem
brax 0.14.2 still calls `jax.device_put_replicated`, removed from jax ~0.8. `jax.pmap` still exists, so re-supplying the helper is enough.

## Provides (only if missing)
| Symbol | Behavior |
| --- | --- |
| `jax.device_put_replicated(x, devices)` | stack pytree `x` across a new leading device axis |
| `jax.device_put_sharded(shards, devices)` | stack per-device pytrees along leading axis |

## Notes
- No-op if jax already provides them.
- Correct for the single-GPU case (pmap consumes the leading axis).
- Imported automatically by `train_locomotion.py`, `train_football.py`, `render_policy.py`.
