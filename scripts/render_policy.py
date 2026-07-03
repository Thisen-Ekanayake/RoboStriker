"""Render an HD eval video from a saved Go2Football checkpoint (no retraining).

Rebuilds the brax PPO inference function from a run's `params` and renders a
rollout at the requested resolution.

    python scripts/render_policy.py                       # latest run, 1080p
    python scripts/render_policy.py --run runs/Go2Football-YYYYmmdd-HHMMSS
    python scripts/render_policy.py --res 720 --steps 800 --out my_clip.mp4
"""
import argparse
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
import _jax_compat  # noqa: F401

import jax
import mediapy as media
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

import robostriker
from mujoco_playground import registry

RUNS = Path(__file__).resolve().parent.parent / "runs"
VIDEO_RES = {"1080": (1080, 1920), "720": (720, 1280), "480": (480, 854)}


def latest_run() -> Path:
    runs = sorted(RUNS.glob("Go2Football-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no runs/Go2Football-* checkpoints found; train first")
    return runs[-1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="run dir (default: latest Go2Football-*)")
    p.add_argument("--res", default="1080", choices=list(VIDEO_RES))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--camera", default="track")
    p.add_argument("--out", default=None, help="output mp4 (default: <run>/eval_<res>p.mp4)")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else latest_run()
    params_path = run_dir / "params"
    if not params_path.exists():
        raise SystemExit(f"no params in {run_dir}")
    out_path = Path(args.out) if args.out else run_dir / f"eval_{args.res}p.mp4"

    robostriker.register()
    cfg = registry.get_default_config(robostriker.ENV_NAME)
    cfg.impl = "jax"
    env = registry.load(robostriker.ENV_NAME, config=cfg)

    # Rebuild the PPO policy network exactly as train_football did.
    nf = dict(robostriker.brax_ppo_config().network_factory)
    ppo_network = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize, **nf,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_network)
    params = model.load_params(str(params_path))
    policy = jax.jit(make_policy(params, deterministic=True))

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    print(f"rendering {run_dir.name} at {args.res}p ({args.steps} steps)...")
    rng = jax.random.PRNGKey(1)
    state = reset(rng)
    rollout = [state]
    scored = 0
    for _ in range(args.steps):
        rng, k = jax.random.split(rng)
        action, _ = policy(state.obs, k)
        state = step(state, action)
        rollout.append(state)
        if bool(state.done):
            scored += int(float(state.metrics["scored"]) > 0)
            rng, k = jax.random.split(rng)
            state = reset(k)

    height, width = VIDEO_RES[args.res]
    frames = env.render(rollout, camera=args.camera, height=height, width=width)
    media.write_video(str(out_path), frames, fps=1.0 / env.dt)
    print(f"wrote {out_path} ({width}x{height})  goals scored in clip: {scored}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
