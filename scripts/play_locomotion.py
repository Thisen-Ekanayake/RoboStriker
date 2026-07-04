"""Keyboard teleop for a trained Playground joystick locomotion policy.

Drive the quadruped around live in the MuJoCo viewer: the joystick env's
command vector (vx, vy, yaw-rate) is pinned to keyboard-controlled values
every control step (the env's internal command resampling is disabled by
pushing ``steps_until_next_cmd`` out of reach). Mouse-drag forces from the
GUI are forwarded into the MJX physics, same as play_football.py.

    python scripts/play_locomotion.py                      # latest checkpoint
    python scripts/play_locomotion.py --run runs/Go1JoystickFlatTerrain-...
    python scripts/play_locomotion.py --headless --steps 200

Keys (viewer window):
    W/S    vx  +/- 0.25 m/s        A/D  vy  +/- 0.25 m/s (left positive)
    Q/E    yaw-rate +/- 0.25 rad/s X    stop (zero command)
    Space  pause                   R    reset episode
    Ctrl + right-drag  apply force to any body

Commands are clipped to the training ranges (+-1.5, +-0.8, +-1.2).
"""
import argparse
import os
import sys
import time
from pathlib import Path

# The GUI needs GLFW; env.sh exports MUJOCO_GL=egl for headless training.
if "--headless" not in sys.argv:
    os.environ["MUJOCO_GL"] = "glfw"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
import _jax_compat  # noqa: F401

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from mujoco_playground import registry
from mujoco_playground.config import locomotion_params

RUNS = Path(__file__).resolve().parent.parent / "runs"
CMD_LIMIT = np.array([1.5, 0.8, 1.2])  # joystick training ranges (cmd_a)
CMD_STEP = 0.25


def latest_run(env_name: str) -> Path:
    runs = sorted(RUNS.glob(f"{env_name}-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"no runs/{env_name}-* checkpoints found; train first")
    return runs[-1]


def build_policy(env, env_name: str, run_dir: Path):
    ppo_params = locomotion_params.brax_ppo_config(env_name)
    nf = dict(ppo_params.network_factory) if "network_factory" in ppo_params else {}
    if ppo_params.get("normalize_observations", False):
        nf["preprocess_observations_fn"] = running_statistics.normalize
    ppo_network = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size, **nf)
    make_policy = ppo_networks.make_inference_fn(ppo_network)
    params = model.load_params(str(run_dir / "params"))
    return jax.jit(make_policy(params, deterministic=True))


class Teleop:
    """Keyboard state (viewer thread) -> command vector (main loop)."""

    def __init__(self):
        self.cmd = np.zeros(3)
        self.paused = False
        self.reset = False

    def key_callback(self, keycode: int) -> None:
        delta = {
            ord('W'): (0, +CMD_STEP), ord('S'): (0, -CMD_STEP),
            ord('A'): (1, +CMD_STEP), ord('D'): (1, -CMD_STEP),
            ord('Q'): (2, +CMD_STEP), ord('E'): (2, -CMD_STEP),
        }
        if keycode in delta:
            i, d = delta[keycode]
            self.cmd[i] = np.clip(self.cmd[i] + d, -CMD_LIMIT[i], CMD_LIMIT[i])
            print(f"cmd: vx={self.cmd[0]:+.2f} vy={self.cmd[1]:+.2f} "
                  f"yaw={self.cmd[2]:+.2f}")
        elif keycode == ord('X'):
            self.cmd[:] = 0.0
            print("cmd: stop")
        elif keycode == ord(' '):
            self.paused = not self.paused
            print("paused" if self.paused else "resumed")
        elif keycode == ord('R'):
            self.reset = True


def pin_command(state, cmd: np.ndarray):
    """Override the env's sampled command and postpone its resampling."""
    state.info["command"] = jp.asarray(cmd, dtype=jp.float32)
    state.info["steps_until_next_cmd"] = jp.full_like(
        state.info["steps_until_next_cmd"], 1_000_000)
    return state


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Go1JoystickFlatTerrain")
    p.add_argument("--run", default=None, help="run dir (default: latest <env>-*)")
    p.add_argument("--headless", action="store_true",
                   help="no window; run --steps with a fixed forward command")
    p.add_argument("--steps", type=int, default=200, help="steps in --headless mode")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else latest_run(args.env)
    if not (run_dir / "params").exists():
        raise SystemExit(f"no params in {run_dir}")

    cfg = registry.get_default_config(args.env)
    if "impl" in cfg:
        cfg.impl = "jax"
    env = registry.load(args.env, config=cfg)

    policy = build_policy(env, args.env, run_dir)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    print(f"checkpoint: {run_dir.name}")
    print("JIT-compiling policy + env step (first run can take 1-3 min)...")
    t0 = time.perf_counter()
    rng = jax.random.PRNGKey(0)
    rng, k = jax.random.split(rng)
    state = pin_command(reset(k), np.zeros(3))
    a, _ = policy(state.obs, jax.random.PRNGKey(1))
    state_w = step(state, a)
    jax.block_until_ready(state_w.data.qpos)
    print(f"compiled in {time.perf_counter() - t0:.0f}s")

    if args.headless:
        cmd = np.array([0.8, 0.0, 0.0])
        state = pin_command(state, cmd)
        start_xy = np.asarray(jax.device_get(state.data.qpos[0:2]))
        rewards = []
        for _ in range(args.steps):
            rng, k = jax.random.split(rng)
            action, _ = policy(state.obs, k)
            state = pin_command(step(state, action), cmd)
            rewards.append(float(state.reward))
            if bool(state.done):
                rng, k = jax.random.split(rng)
                state = pin_command(reset(k), cmd)
        end_xy = np.asarray(jax.device_get(state.data.qpos[0:2]))
        dist = float(np.linalg.norm(end_xy - start_xy))
        print(f"headless OK: {args.steps} steps @ cmd {cmd.tolist()}, "
              f"moved {dist:.2f} m, mean reward {np.mean(rewards):.3f}")
        return 0

    import mujoco.viewer  # needs a display; import only in interactive mode

    teleop = Teleop()
    print("keys: W/S vx | A/D vy | Q/E yaw | X stop | Space pause | R reset | "
          "Ctrl+right-drag to apply forces")

    mjd = mujoco.MjData(env.mj_model)

    def sync_display(state):
        mjd.qpos[:] = np.asarray(jax.device_get(state.data.qpos))
        mjd.qvel[:] = np.asarray(jax.device_get(state.data.qvel))
        mujoco.mj_forward(env.mj_model, mjd)

    sync_display(state)
    with mujoco.viewer.launch_passive(
        env.mj_model, mjd, key_callback=teleop.key_callback
    ) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()

            if teleop.reset:
                teleop.reset = False
                rng, k = jax.random.split(rng)
                state = pin_command(reset(k), teleop.cmd)

            if not teleop.paused:
                rng, k = jax.random.split(rng)
                action, _ = policy(state.obs, k)
                xfrc = jp.asarray(mjd.xfrc_applied, dtype=jp.float32)
                state = state.replace(
                    data=state.data.replace(xfrc_applied=xfrc))
                state = pin_command(step(state, action), teleop.cmd)
                if bool(state.done):
                    print("episode over (fell); resetting")
                    rng, k = jax.random.split(rng)
                    state = pin_command(reset(k), teleop.cmd)

            sync_display(state)
            mjd.xfrc_applied[:] = 0.0
            viewer.sync()

            leftover = env.dt - (time.perf_counter() - t0)
            if leftover > 0:
                time.sleep(leftover)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
