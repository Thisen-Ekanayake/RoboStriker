"""Train the RoboStriker Go2 football policy with brax PPO on MJX/GPU.

Domain randomization (friction / mass / motor strength / ball contact) is wired
into PPO via `randomization_fn`; in-env randomization (actuator latency, external
pushes, ball placement, sensor noise) lives in the env itself.

Quick end-to-end check (~a few min after compile):
    python scripts/train_football.py --quick

Fuller run (fits ~8 GB at num_envs 2048-4096):
    python scripts/train_football.py --num-envs 4096
"""
import argparse
import functools
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
import _jax_compat  # noqa: F401  # restores device_put_replicated for brax on jax>=0.8

import jax
import mediapy as media
from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

import robostriker
from mujoco_playground import registry, wrapper

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


# Named video resolutions (height, width), all 16:9.
VIDEO_RES = {"1080": (1080, 1920), "720": (720, 1280), "480": (480, 854)}


def render_rollout(env, make_inference_fn, params, out_path: Path,
                   steps: int = 500, res: str = "1080"):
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
            rng, k = jax.random.split(rng)
            state = reset(k)

    height, width = VIDEO_RES[res]
    frames = env.render(rollout, camera="track", height=height, width=width)
    media.write_video(str(out_path), frames, fps=1.0 / env.dt)
    print(f"wrote {out_path} ({width}x{height})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=4096,
                   help="parallel envs; power of two (1024/2048/4096) for 8 GB")
    p.add_argument("--num-timesteps", type=int, default=None)
    p.add_argument("--quick", action="store_true",
                   help="tiny run to verify the pipeline end-to-end")
    p.add_argument("--no-domain-rand", action="store_true",
                   help="disable the PPO-side domain randomization")
    p.add_argument("--impl", default="jax", choices=["jax", "warp"])
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--video-res", default="1080", choices=list(VIDEO_RES),
                   help="eval video resolution (default 1080p)")
    args = p.parse_args()

    robostriker.register()
    env_name = robostriker.ENV_NAME

    ppo_params = robostriker.brax_ppo_config()
    ppo_params.num_envs = args.num_envs
    if args.quick:
        ppo_params.num_timesteps = 3_000_000
        ppo_params.num_envs = min(int(ppo_params.num_envs), 1024)
        ppo_params.num_evals = 2
    if args.num_timesteps is not None:
        ppo_params.num_timesteps = args.num_timesteps

    print(f"env={env_name}  backend={jax.default_backend()}")
    print(f"num_envs={ppo_params.num_envs}  num_timesteps={ppo_params.num_timesteps}")

    env_cfg = registry.get_default_config(env_name)
    env_cfg.impl = args.impl
    env = registry.load(env_name, config=env_cfg)
    eval_env = registry.load(env_name, config=env_cfg)

    randomization_fn = None
    if not args.no_domain_rand:
        randomization_fn = robostriker.make_domain_randomizer(env)

    training_params = dict(ppo_params)
    nf = training_params.pop("network_factory")
    network_factory = functools.partial(ppo_networks.make_ppo_networks, **nf)

    def progress(step, metrics):
        r = metrics.get("eval/episode_reward", float("nan"))
        scored = metrics.get("eval/episode_scored", float("nan"))
        print(f"  step {step:>11,}  eval/episode_reward={r:8.3f}  scored={scored}")

    train_fn = functools.partial(
        ppo.train,
        **training_params,
        network_factory=network_factory,
        randomization_fn=randomization_fn,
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
    run_dir = RUNS / f"{env_name}-{stamp}"
    run_dir.mkdir()
    model.save_params(str(run_dir / "params"), params)
    (run_dir / "config.json").write_text(json.dumps(dict(ppo_params), default=str, indent=2))
    print("saved checkpoint ->", run_dir / "params")

    if not args.no_video:
        try:
            render_rollout(eval_env, make_inference_fn, params, run_dir / "eval.mp4",
                           res=args.video_res)
        except Exception as e:
            print("video render skipped:", e)

    print("\n✅ Go2 football training pipeline finished. Artifacts in", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
