"""Batch-evaluate a Go2Football checkpoint across the scenario presets.

For each scenario in ``scenarios/*.yaml``: run N episodes, classify each
outcome (goal / fell / out_of_bounds / timeout), and aggregate goal rate,
mean time-to-goal and mean episode reward. This replaces the binary
success-rate metric with named, replayable failure conditions (the
proposal's "sim-to-real failure metrics are too coarse" gap).

    python scripts/eval_scenarios.py                        # latest run, all scenarios
    python scripts/eval_scenarios.py --episodes 10 --steps 500
    python scripts/eval_scenarios.py --scenario breakaway --run runs/Go2Football-...

Prints a table and writes JSON to runs/scenario-eval-<timestamp>.json for
cross-checkpoint comparison.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
import _jax_compat  # noqa: F401

import jax
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

import robostriker
from robostriker import scenarios as scen
from mujoco_playground import registry

RUNS = Path(__file__).resolve().parent.parent / "runs"


def latest_run() -> Path:
    runs = sorted(RUNS.glob("Go2Football-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no runs/Go2Football-* checkpoints found; train first")
    return runs[-1]


def build_policy(env, run_dir: Path):
    nf = dict(robostriker.brax_ppo_config().network_factory)
    ppo_network = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize, **nf,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_network)
    params = model.load_params(str(run_dir / "params"))
    return jax.jit(make_policy(params, deterministic=True))


def classify(state) -> str:
    """Terminal-state outcome (mirrors football.py:_get_termination)."""
    if float(state.metrics["scored"]) > 0:
        return "goal"
    qpos = np.asarray(jax.device_get(state.data.qpos))
    w, x, y, z = qpos[3:7]
    up_z = 1.0 - 2.0 * (x * x + y * y)
    if qpos[2] < 0.18 or up_z < 0.0:
        return "fell"
    return "out_of_bounds"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="run dir (default: latest Go2Football-*)")
    p.add_argument("--episodes", type=int, default=5, help="episodes per scenario")
    p.add_argument("--steps", type=int, default=500, help="max steps per episode (50 Hz)")
    p.add_argument("--scenario", default=None, help="only scenarios whose name contains this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output JSON (default: runs/scenario-eval-<ts>.json)")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else latest_run()
    if not (run_dir / "params").exists():
        raise SystemExit(f"no params in {run_dir}")

    presets = scen.load_all()
    if args.scenario:
        presets = [s for s in presets if args.scenario in s.name]
    if not presets:
        raise SystemExit("no scenarios matched (see scenarios/*.yaml)")

    robostriker.register()
    cfg = registry.get_default_config(robostriker.ENV_NAME)
    cfg.impl = "jax"
    env = registry.load(robostriker.ENV_NAME, config=cfg)

    policy = build_policy(env, run_dir)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    print(f"checkpoint: {run_dir.name}  episodes/scenario: {args.episodes}  "
          f"max steps: {args.steps}")
    print("JIT-compiling (first episode is slow)...")

    rng = jax.random.PRNGKey(args.seed)
    results = {}
    t_start = time.perf_counter()
    for scenario in presets:
        counts = {"goal": 0, "fell": 0, "out_of_bounds": 0, "timeout": 0}
        goal_times, ep_rewards = [], []
        for _ in range(args.episodes):
            rng, k = jax.random.split(rng)
            state = scen.apply(reset(k), scenario)
            total_reward = 0.0
            result = "timeout"
            for t in range(args.steps):
                rng, k = jax.random.split(rng)
                action, _ = policy(state.obs, k)
                state = step(state, action)
                total_reward += float(state.reward)
                if bool(state.done):
                    result = classify(state)
                    if result == "goal":
                        goal_times.append((t + 1) * float(env.dt))
                    break
            counts[result] += 1
            ep_rewards.append(total_reward)

        n = args.episodes
        results[scenario.name] = {
            "description": scenario.description.strip(),
            **counts,
            "goal_rate": counts["goal"] / n,
            "mean_time_to_goal_s": float(np.mean(goal_times)) if goal_times else None,
            "mean_episode_reward": float(np.mean(ep_rewards)),
        }
        r = results[scenario.name]
        ttg = f"{r['mean_time_to_goal_s']:.1f}s" if goal_times else "  — "
        print(f"  {scenario.name:<18} goals {counts['goal']}/{n}  "
              f"fell {counts['fell']}  oob {counts['out_of_bounds']}  "
              f"timeout {counts['timeout']}  t2g {ttg}  "
              f"reward {r['mean_episode_reward']:7.2f}")

    out_path = (Path(args.out) if args.out else
                RUNS / f"scenario-eval-{datetime.now():%Y%m%d-%H%M%S}.json")
    out_path.write_text(json.dumps({
        "run": run_dir.name,
        "episodes": args.episodes,
        "max_steps": args.steps,
        "seed": args.seed,
        "scenarios": results,
    }, indent=2))
    print(f"wrote {out_path}  ({time.perf_counter() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
