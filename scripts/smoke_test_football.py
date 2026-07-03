"""Build and step the RoboStriker Go2 football env, to prove the MJX model works.

Run:  python scripts/smoke_test_football.py [--steps 20]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

import jax
import jax.numpy as jp

import robostriker
from mujoco_playground import registry


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()

    robostriker.register()
    print("registered:", robostriker.ENV_NAME, "| backend:", jax.default_backend())

    cfg = registry.get_default_config(robostriker.ENV_NAME)
    env = registry.load(robostriker.ENV_NAME, config=cfg)

    print("action_size     :", env.action_size)
    print("nq / nv / ngeom :", env.mjx_model.nq, env.mjx_model.nv, env.mjx_model.ngeom)
    print("impl            :", cfg.impl)

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    rng = jax.random.PRNGKey(0)
    state = reset(rng)
    obs_shapes = jax.tree_util.tree_map(lambda x: tuple(x.shape), state.obs)
    print("obs shapes      :", obs_shapes)

    print("\nStepping with random actions (first step JIT-compiles)...")
    for i in range(args.steps):
        rng, k = jax.random.split(rng)
        action = jax.random.uniform(k, (env.action_size,), minval=-1.0, maxval=1.0)
        state = step(state, action)
        if i % max(1, args.steps // 10) == 0 or i == args.steps - 1:
            ball = env.get_ball_pos(state.data)
            print(
                f"  step {i:>3}: reward={float(state.reward):+.4f}  "
                f"done={bool(state.done)}  "
                f"scored={float(state.metrics['scored']):.0f}  "
                f"ball_xy=({float(ball[0]):+.2f},{float(ball[1]):+.2f})"
            )

    print("\n✅ Go2 football smoke test passed on", jax.default_backend())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
