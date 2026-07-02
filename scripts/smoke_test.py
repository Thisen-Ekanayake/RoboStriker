"""Load a MuJoCo Playground Unitree env and step it, to prove the MJX stack works.

Run:  python scripts/smoke_test.py [--env Go1JoystickFlatTerrain]
"""
import argparse

import jax
from mujoco_playground import registry


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Go1JoystickFlatTerrain")
    p.add_argument("--steps", type=int, default=5)
    args = p.parse_args()

    print("Available Unitree envs:",
          [e for e in registry.ALL_ENVS if e.startswith("Go1")])
    print(f"\nLoading: {args.env}  (backend={jax.default_backend()})")

    cfg = registry.get_default_config(args.env)
    if "impl" in cfg:
        cfg.impl = "jax"  # pure-JAX MJX; the default 'warp' needs mujoco_warp
    env = registry.load(args.env, config=cfg)
    print("impl          :", cfg.get("impl", "n/a"))
    print("episode_length:", getattr(cfg, "episode_length", "n/a"))
    print("action_size   :", env.action_size)

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    rng = jax.random.PRNGKey(0)
    state = reset(rng)
    obs_shapes = jax.tree_util.tree_map(lambda x: tuple(x.shape), state.obs)
    print("obs shapes    :", obs_shapes)

    print("\nStepping with random actions (first step JIT-compiles)...")
    for i in range(args.steps):
        rng, k = jax.random.split(rng)
        action = jax.random.uniform(k, (env.action_size,), minval=-1.0, maxval=1.0)
        state = step(state, action)
        print(f"  step {i}: reward={float(state.reward):+.4f}  done={bool(state.done)}")

    print("\n✅ Smoke test passed — Playground env runs on", jax.default_backend())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
