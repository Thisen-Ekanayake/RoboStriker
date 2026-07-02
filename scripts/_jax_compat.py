"""Compatibility shims for running brax 0.14.2 on jax >= 0.8.

brax 0.14.2 (latest release) still calls `jax.device_put_replicated`, a pmap-era
helper that jax removed around 0.8. jax.pmap itself is still present, so
re-supplying these two helpers is enough to run brax training on jax 0.10.x
without downgrading the CUDA-matched jax / jaxlib / cuda-plugin stack.

Import this module *before* calling brax training:  `import _jax_compat`.
Safe no-op on jax versions that still provide the originals.
"""
import jax
import jax.numpy as jnp


def _device_put_replicated(x, devices):
    """Replicate pytree `x` across `devices`, adding a leading device axis.

    pmap consumes the leading axis and handles per-device placement, so an
    explicit sharding is unnecessary (correct for the single-GPU case here).
    """
    n = len(list(devices))
    return jax.tree_util.tree_map(
        lambda a: jnp.stack([jnp.asarray(a)] * n, axis=0), x
    )


def _device_put_sharded(shards, devices):
    """Stack a per-device sequence of pytrees along a new leading device axis."""
    shards = list(shards)
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *shards)


if not hasattr(jax, "device_put_replicated"):
    jax.device_put_replicated = _device_put_replicated
if not hasattr(jax, "device_put_sharded"):
    jax.device_put_sharded = _device_put_sharded
