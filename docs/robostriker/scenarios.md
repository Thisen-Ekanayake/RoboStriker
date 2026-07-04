# robostriker/scenarios.py

Named start-state **scenarios** for the football task: robot pose, ball
position, optional ball velocity. Presets are team-editable YAML in
`scenarios/*.yaml` (repo root) — no code changes needed to add one.

## API
| Symbol | Note |
| --- | --- |
| `Scenario` | frozen dataclass; `None` fields keep the reset's value |
| `load(path)` / `load_all(dir)` | YAML → `Scenario` (sorted by filename) |
| `apply(state, scenario)` | overwrite a freshly reset env state |

## YAML schema
```yaml
name: breakaway
description: Ball close to the target goal.
robot: {xy: [1.2, 0.0], yaw: 0.0}       # yaw in rad; optional
ball:  {xy: [2.0, 0.0], vel_xy: [0, 0]} # vel_xy optional
```

## Notes
- qpos/qvel layout: robot free joint `qpos[0:7]` / `qvel[0:6]`, legs
  `qpos[7:19]`, ball free joint `qpos[19:26]` / `qvel[18:24]` (see
  `scene_football.xml`).
- `apply()` refreshes `prev_robot_to_ball` / `prev_ball_to_goal` so the first
  step gets no phantom progress reward.
- The first action after `apply()` is computed from pre-teleport observations
  (one control step of staleness — within the env's trained 1–3-step action
  delay, Gap 2).
- Keep positions inside the field: `FIELD_HALF_X=4.0`, `FIELD_HALF_Y=2.5`,
  goal plane at `GOAL_X=3.0` (`go2_constants.py`).
