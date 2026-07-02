"""Train a Unitree Go1 locomotion (joystick) policy with brax PPO on MJX/GPU.

Tuned to fit an 8 GB laptop GPU by lowering num_envs. This is the sanity-check /
starter pipeline for RoboStriker; porting the config to the Go2 football task is
the follow-up research work.

Quick end-to-end check (~1-2 min after compile):
    python scripts/train_locomotion.py --quick

Fuller run:
    python scripts/train_locomotion.py --num-envs 2048

Notes for 8 GB VRAM:
  * num_envs must divide (batch_size * num_minibatches); for the Go1 configs that
    means use powers of two: 1024 / 2048 / 4096. Default 2048 is a safe fit.
"""
import argparse
import functools
import json
from datetime import datetime
from pathlib import Path

import _jax_compat  # noqa: F401  # restores device_put_replicated for brax on jax>=0.8

import jax
import mediapy as media
from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def render_rollout(env, make_inference_fn, params, out_path: Path, steps: int = 500):
    """Roll out the trained policy deterministically and save an mp4."""
    policy = jax.jit(make_inference_fn(params, deterministic=True))
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    rng = jax.random.PRNGKey(1)
    state = reset(rng)
    rollout = [state]
    for _ in range(steps):
        rng, k = jax.random.split(rng)
        action, _ = policy(state.obs, k)
        state = step(state, action)
        rollout.append(state)
        if bool(state.done):
            state = reset(rng)

    frames = env.render(rollout)
    media.write_video(str(out_path), frames, fps=1.0 / env.dt)
    print("wrote", out_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Go1JoystickFlatTerrain")
    p.add_argument("--num-envs", type=int, default=2048,
                   help="parallel envs; power of two (1024/2048/4096) for 8 GB")
    p.add_argument("--num-timesteps", type=int, default=None,
                   help="override total env steps")
    p.add_argument("--quick", action="store_true",
                   help="tiny run to verify the pipeline end-to-end")
    p.add_argument("--impl", default="jax", choices=["jax", "warp", "cpp"],
                   help="MJX backend; 'jax' works out of the box, 'warp' needs mujoco_warp")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    ppo_params = locomotion_params.brax_ppo_config(args.env)
    ppo_params.num_envs = args.num_envs
    if "num_eval_envs" in ppo_params:
        ppo_params.num_eval_envs = min(int(ppo_params.num_eval_envs), args.num_envs)
    if args.quick:
        ppo_params.num_timesteps = 3_000_000
        ppo_params.num_envs = min(int(ppo_params.num_envs), 1024)
        ppo_params.num_evals = 2
    if args.num_timesteps is not None:
        ppo_params.num_timesteps = args.num_timesteps

    print(f"env={args.env}  backend={jax.default_backend()}")
    print(f"num_envs={ppo_params.num_envs}  num_timesteps={ppo_params.num_timesteps}")

    env_cfg = registry.get_default_config(args.env)
    if "impl" in env_cfg:
        env_cfg.impl = args.impl  # 'warp' default needs mujoco_warp; 'jax' always works
    env = registry.load(args.env, config=env_cfg)
    eval_env = registry.load(args.env, config=env_cfg)

    training_params = dict(ppo_params)
    network_factory = ppo_networks.make_ppo_networks
    if "network_factory" in training_params:
        nf = training_params.pop("network_factory")
        network_factory = functools.partial(ppo_networks.make_ppo_networks, **nf)

    def progress(step, metrics):
        r = metrics.get("eval/episode_reward", float("nan"))
        print(f"  step {step:>11,}  eval/episode_reward={r:8.3f}")

    train_fn = functools.partial(
        ppo.train,
        **training_params,
        network_factory=network_factory,
        progress_fn=progress,
    )

    print("Training... (the first step JIT-compiles; expect a slow start)")
    make_inference_fn, params, _ = train_fn(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
    )

    RUNS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS / f"{args.env}-{stamp}"
    run_dir.mkdir()
    model.save_params(str(run_dir / "params"), params)
    (run_dir / "config.json").write_text(json.dumps(dict(ppo_params), default=str, indent=2))
    print("saved checkpoint ->", run_dir / "params")

    if not args.no_video:
        try:
            render_rollout(eval_env, make_inference_fn, params, run_dir / "eval.mp4")
        except Exception as e:  # rendering is optional; don't fail the run
            print("video render skipped:", e)

    print("\n✅ Training pipeline finished. Artifacts in", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
