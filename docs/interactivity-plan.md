# Interactivity implementation plan

Implementation plan for [interactivity.md](interactivity.md). Phase 1 is
implemented; Phases 2–3 are scoped but not started.

## Phase 1 — in-repo interactive tooling (implemented)

| # | Item | Files | Status |
| --- | --- | --- | --- |
| 1.1 | Scenario module + presets | `robostriker/scenarios.py`, `scenarios/*.yaml` | ✅ |
| 1.2 | Interactive football viewer | `scripts/play_football.py` | ✅ |
| 1.3 | Keyboard teleop (locomotion) | `scripts/play_locomotion.py` | ✅ |
| 1.4 | Batch scenario evaluation | `scripts/eval_scenarios.py` | ✅ |
| 1.5 | Docs + README | `docs/*`, `README.md` | ✅ |

### 1.1 Scenario module

- `robostriker/scenarios.py`: `Scenario` dataclass (robot xy/yaw, ball xy,
  ball velocity), YAML loader, and `apply(state, scenario)` that overwrites a
  freshly reset env state.
- Presets in `scenarios/*.yaml` at the repo root (team-editable, no code):
  kickoff, ball-behind, breakaway, own-goal-danger, rolling-ball, sideline.
- Positions respect the field geometry in `go2_constants.py`
  (`FIELD_HALF_X=4.0`, `FIELD_HALF_Y=2.5`, `GOAL_X=3.0`).

### 1.2 Interactive football viewer (`play_football.py`)

Architecture: the **MJX env stays in the loop** — `env.reset`/`env.step` jitted
exactly as in training, so the policy sees the identical observation pipeline
(noise, 1–3-step action-delay buffer, sensor addressing). A C MuJoCo `MjData`
is a *display mirror*: qpos/qvel are copied MJX→`MjData` each control step for
`mujoco.viewer.launch_passive`, and the GUI's mouse-drag forces
(`MjData.xfrc_applied`) are copied back into the MJX state, so dragging bodies
in the window perturbs the real physics.

- Hotkeys: `Space` pause, `R` reset, `B` random ball teleport, `P` shove robot,
  `1–9` scenario presets. `Ctrl+right-drag` = GUI force perturbation.
- Random in-env pushes (`push_config`) are **disabled by default** in
  interactive mode — the human is the disturbance source (`--pushes`
  re-enables).
- `--speed` scales real-time pacing (slow-motion demos), `--headless --steps N`
  runs the same loop windowless (smoke test / CI).
- `MUJOCO_GL`: `env.sh` exports `egl` (headless training); the script forces
  `glfw` before importing mujoco unless `--headless`.

### 1.3 Keyboard teleop (`play_locomotion.py`)

The Playground joystick env resamples `state.info["command"]` internally; the
script pins it every step (and sets `steps_until_next_cmd` huge) so the human
command wins. Keys: `W/S` vx ±0.25, `A/D` vy ±0.25, `Q/E` yaw ±0.25, `X` stop,
clipped to the training command ranges (±1.5, ±0.8, ±1.2). Same viewer/mirror/
perturbation pattern as 1.2. Works with the existing
`runs/Go1JoystickFlatTerrain-*` checkpoint; retrain on Go2 later.

### 1.4 Batch scenario evaluation (`eval_scenarios.py`)

For each scenario × N episodes: reset, apply scenario, roll out, classify the
outcome (`goal` / `fell` / `out_of_bounds` / `timeout`), aggregate goal rate,
mean time-to-goal and mean reward. Prints a table and writes JSON to
`runs/scenario-eval-<timestamp>.json` for cross-checkpoint comparison. This is
the fine-grained failure metric the proposal's Gap 3 (sim-to-real metrics)
asks for.

### Design decisions

- **MJX in the loop, not CPU MuJoCo.** Reimplementing the 65-d observation
  pipeline for C MuJoCo risks silent divergence from training; mirroring
  display state is trivially correct. CPU-MuJoCo play is Phase 2 (as a
  deliberate sim-to-sim experiment, not an interactivity mechanism).
- **Scenario application is one step "stale".** `apply()` rewrites
  qpos/qvel after `env.reset`, so the first action is computed from
  pre-teleport observations. The env itself delays actions by 1–3 control
  steps (Gap 2), so one step of staleness is inside the trained regime;
  progress-reward trackers (`prev_robot_to_ball`, `prev_ball_to_goal`) are
  refreshed to avoid phantom progress rewards.
- **Friction/model randomization is not scenario-controllable** in v1:
  `mjx.Model` fields are baked into the jitted step. Doing this cleanly means
  re-creating the env per scenario (slow) or vmapping over models (Phase 2).

## Phase 2 — external tools & hardware bridge (next)

| # | Item | Notes |
| --- | --- | --- |
| 2.1 | `unitree_mujoco` SDK-in-the-loop | Unitree's sim; same DDS interface as the real Go2. Develop/test the Phase III ROS2↔SDK bridge with zero hardware time. Needs `unitree_sdk2py` + CycloneDDS install. |
| 2.2 | Gamepad support | `pygame` joystick → same command vector as WASD teleop; later the same mapping drives the real robot. |
| 2.3 | CPU-MuJoCo play mode | Sim-to-sim transfer check (MJX-trained policy on the C MuJoCo solver); requires reimplementing the obs pipeline against `MjData` — validate against MJX obs step-by-step. |
| 2.4 | rerun.io telemetry | Log reward terms / ball velocity / contacts alongside 3D; scrubbable timeline. `pip install rerun-sdk`. |

## Phase 3 — stretch

| # | Item | Notes |
| --- | --- | --- |
| 3.1 | Browser demo | Policy → ONNX (`onnxruntime-web`) + `mujoco_wasm`; drag-the-robot webpage for WSO2 stakeholders. |
| 3.2 | Humanoid opponent | Fold `scenes/humanoid_go2/` into the football scene as a keyboard-driven goalkeeper/obstacle. |

## Testing

Automated (no display needed):

```bash
source env.sh
python scripts/play_football.py --headless --steps 200     # checkpoint + env step
python scripts/play_locomotion.py --headless --steps 200   # teleop command injection
python scripts/eval_scenarios.py --episodes 1 --steps 200   # scenario harness end-to-end
```

Manual (needs a display; can't be auto-verified):

- [ ] Viewer window opens; robot plays in real time at `--speed 1`.
- [ ] Ctrl+right-drag on the ball/robot visibly perturbs physics.
- [ ] `R`/`B`/`P`/`Space`/`1–9` hotkeys behave as documented.
- [ ] WASD teleop drives the Go1 in `play_locomotion.py`.
