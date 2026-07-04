"""Interactive viewer for a trained Go2Football policy.

Runs a checkpoint live in the MuJoCo viewer instead of rendering an MP4: watch
the Go2 chase, dribble and score in real time, drag the robot or ball around
with the mouse, shove the robot, and jump between scenario presets.

The MJX environment stays in the loop (the policy sees the exact training
observation pipeline — noise, action-delay buffer, sensors); the C MuJoCo
``MjData`` is only a display mirror for the viewer. Mouse-drag forces from the
GUI (``xfrc_applied``) are copied back into the MJX state each control step,
so GUI perturbations act on the real physics.

    python scripts/play_football.py                        # latest checkpoint
    python scripts/play_football.py --run runs/Go2Football-YYYYmmdd-HHMMSS
    python scripts/play_football.py --scenario breakaway --speed 0.5
    python scripts/play_football.py --headless --steps 200 # windowless smoke test

Keys (viewer window):
    Space  pause / resume          R  reset episode
    B      teleport ball to a random spot
    P      shove the robot (random horizontal velocity kick)
    1-9    load scenario preset (see scenarios/*.yaml)
    Ctrl + right-drag  apply force to any body (robot, ball)
"""
import argparse
import os
import sys
import time
from pathlib import Path

# The GUI needs GLFW; env.sh exports MUJOCO_GL=egl for headless training,
# which breaks the interactive window. Must be set before mujoco imports.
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


def outcome(state) -> str:
    if float(state.metrics["scored"]) > 0:
        return "GOAL!"
    qpos = np.asarray(jax.device_get(state.data.qpos))
    w, x, y, z = qpos[3:7]
    up_z = 1.0 - 2.0 * (x * x + y * y)
    if qpos[2] < 0.18 or up_z < 0.0:
        return "fell"
    return "out of bounds"


class Controls:
    """Flags set by the viewer key callback (viewer thread), consumed by the
    main loop. Single writes of ints/bools, so no locking needed."""

    def __init__(self, n_scenarios: int):
        self.n_scenarios = n_scenarios
        self.paused = False
        self.reset = False
        self.random_ball = False
        self.push = False
        self.scenario_idx = None  # 0-based index into the preset list

    def key_callback(self, keycode: int) -> None:
        if keycode == ord(' '):
            self.paused = not self.paused
            print("paused" if self.paused else "resumed")
        elif keycode == ord('R'):
            self.reset = True
        elif keycode == ord('B'):
            self.random_ball = True
        elif keycode == ord('P'):
            self.push = True
        elif ord('1') <= keycode <= ord('9'):
            idx = keycode - ord('1')
            if idx < self.n_scenarios:
                self.scenario_idx = idx


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="run dir (default: latest Go2Football-*)")
    p.add_argument("--scenario", default=None, help="start from this scenario preset")
    p.add_argument("--speed", type=float, default=1.0,
                   help="real-time factor (0.5 = slow motion)")
    p.add_argument("--pushes", action="store_true",
                   help="keep the env's random push disturbances on (default: off; "
                        "in interactive mode the human is the disturbance source)")
    p.add_argument("--headless", action="store_true",
                   help="no window; run --steps control steps as a smoke test")
    p.add_argument("--steps", type=int, default=200, help="steps in --headless mode")
    args = p.parse_args()

    run_dir = Path(args.run) if args.run else latest_run()
    if not (run_dir / "params").exists():
        raise SystemExit(f"no params in {run_dir}")

    presets = scen.load_all()
    scenario = None
    if args.scenario:
        matches = [s for s in presets if args.scenario in s.name]
        if not matches:
            raise SystemExit(
                f"no scenario matching {args.scenario!r}; "
                f"available: {[s.name for s in presets]}")
        scenario = matches[0]

    robostriker.register()
    cfg = registry.get_default_config(robostriker.ENV_NAME)
    cfg.impl = "jax"
    if not args.pushes:
        cfg.push_config.enable = False
    env = registry.load(robostriker.ENV_NAME, config=cfg)

    policy = build_policy(env, run_dir)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)

    def new_episode(rng, scenario):
        rng, k = jax.random.split(rng)
        state = reset(k)
        if scenario is not None:
            state = scen.apply(state, scenario)
        return rng, state

    print(f"checkpoint: {run_dir.name}")
    print("JIT-compiling policy + env step (first run can take 1-3 min)...")
    t0 = time.perf_counter()
    rng = jax.random.PRNGKey(0)
    rng, state = new_episode(rng, scenario)
    a, _ = policy(state.obs, jax.random.PRNGKey(1))
    state_w = step(state, a)
    jax.block_until_ready(state_w.data.qpos)
    print(f"compiled in {time.perf_counter() - t0:.0f}s")

    if args.headless:
        goals = episodes = 0
        for _ in range(args.steps):
            rng, k = jax.random.split(rng)
            action, _ = policy(state.obs, k)
            state = step(state, action)
            if bool(state.done):
                episodes += 1
                goals += int(float(state.metrics["scored"]) > 0)
                rng, state = new_episode(rng, scenario)
        print(f"headless OK: {args.steps} steps, {episodes} episode ends, "
              f"{goals} goals")
        return 0

    import mujoco.viewer  # needs a display; import only in interactive mode

    controls = Controls(len(presets))
    if presets:
        print("scenario presets (keys 1-9):")
        for i, s in enumerate(presets):
            print(f"  [{i + 1}] {s.name} — {s.description.strip()}")
    print("keys: Space pause | R reset | B random ball | P push robot | "
          "Ctrl+right-drag to apply forces")

    mjd = mujoco.MjData(env.mj_model)

    def sync_display(state):
        mjd.qpos[:] = np.asarray(jax.device_get(state.data.qpos))
        mjd.qvel[:] = np.asarray(jax.device_get(state.data.qvel))
        mujoco.mj_forward(env.mj_model, mjd)

    target_dt = env.dt / args.speed
    active = scenario
    sync_display(state)
    with mujoco.viewer.launch_passive(
        env.mj_model, mjd, key_callback=controls.key_callback
    ) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()

            if controls.scenario_idx is not None:
                active = presets[controls.scenario_idx]
                controls.scenario_idx = None
                print(f"scenario: {active.name}")
                rng, state = new_episode(rng, active)
            if controls.reset:
                controls.reset = False
                rng, state = new_episode(rng, active)
            if controls.random_ball:
                controls.random_ball = False
                bx = np.random.uniform(*cfg.ball_config.init_x)
                by = np.random.uniform(*cfg.ball_config.init_y)
                state = scen.apply(
                    state, scen.Scenario(name="random-ball", ball_xy=(bx, by)))
            if controls.push:
                controls.push = False
                ang = np.random.uniform(0.0, 2.0 * np.pi)
                mag = np.random.uniform(1.0, 2.0)
                kick = jp.array([mag * np.cos(ang), mag * np.sin(ang)])
                qvel = state.data.qvel.at[0:2].add(kick)
                state = state.replace(data=state.data.replace(qvel=qvel))
                print(f"push: {mag:.1f} m/s")

            if not controls.paused:
                rng, k = jax.random.split(rng)
                action, _ = policy(state.obs, k)
                # Forward GUI mouse-drag forces into the MJX physics.
                xfrc = jp.asarray(mjd.xfrc_applied, dtype=jp.float32)
                state = state.replace(
                    data=state.data.replace(xfrc_applied=xfrc))
                state = step(state, action)
                if bool(state.done):
                    print(f"episode over: {outcome(state)}")
                    rng, state = new_episode(rng, active)

            sync_display(state)
            mjd.xfrc_applied[:] = 0.0
            viewer.sync()  # draws + writes current mouse-drag force into mjd

            leftover = target_dt - (time.perf_counter() - t0)
            if leftover > 0:
                time.sleep(leftover)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
