# robostriker/football.py

`Football(Go2Env)` — the Go2 dribble-and-score task. Implements all Phase-I proposal gaps.

## `default_config()` (key fields)
| Field | Default | Note |
| --- | --- | --- |
| `ctrl_dt / sim_dt` | 0.02 / 0.004 | 50 Hz control, 5 substeps |
| `episode_length` | 1000 | |
| `Kp / Kd` | 35 / 0.5 | PD gains |
| `action_scale` | 0.5 | target = default_pose + action·scale |
| `height_termination` | 0.18 | fall threshold |
| `action_delay` | 1–3 steps | actuator latency (G2) |
| `push_config` | 0–1 m/s every 2–5 s | external pushes (G1) |
| `noise_config` | per-obs scales | observation noise |
| `ball_config.init_x/y` | [-1,2] / [-1.2,1.2] | ball spawn box |
| `impl` | `jax` | MJX backend |

## reset(rng)
- home keyframe + robot xy jitter (±0.3) + yaw jitter (±0.4)
- random ball xy in spawn box, z = ball radius
- samples per-episode `action_delay` and first push time
- inits `info` (action buffer, feet air time, prev distances, goal_pos)

## step(state, action)
1. maybe apply push (impulse to base qvel)
2. latency buffer: push new target, apply `buffer[action_delay]`
3. `mjx_env.step` (n_substeps)
4. contacts, obs, termination, reward
5. update `last_act`, prev distances, metrics

## Observation
| Key | Size | Consumer | Contents |
| --- | --- | --- | --- |
| `state` | 65 | policy | linvel, gyro, gravity, joint pos/vel, last 2 actions, ball rel pos/vel, goal dir, distances (all noisy) |
| `privileged_state` | 144 | value | `state` + true velocities, actuator force, contacts, feet vel/air-time, ball world pos/vel, base height, action_delay |

## Rewards (`_get_reward`, each × scale, summed × dt, clipped [-20,20])
| Term | Scale | Type |
| --- | --- | --- |
| orientation, lin_vel_z, ang_vel_xy | -2 / -0.5 / -0.05 | base cost |
| pose, alive | 0.5 / 0.5 | base reward |
| torques, action_rate, energy, dof_pos_limits | -2e-4 / -0.01 / -1e-3 / -1 | base cost |
| termination | -1 | on fall only |
| feet_air_time, feet_slip | 0.1 / -0.1 | gait |
| approach_ball | 1 | task: robot→ball progress |
| ball_proximity | 0.5 | task: `exp(-d/0.5)` |
| ball_to_goal | 5 | task: ball→goal progress |
| ball_vel_to_goal | 1 | task: directed kick |
| alignment | 0.3 | task: stand goal-side-behind ball |
| goal_scored | 200 | task: sparse bonus |

`energy = Σ τ²·|q̇|` (G3). Progress terms use `(prev−cur)/dt`.

## Termination (`_get_termination`) → (done, fall, scored)
- **fall**: `upvector_z < 0` or `base_z < 0.18`
- **scored**: ball crosses goal plane within mouth + under crossbar
- **oob**: ball or robot outside field
- `done = fall | scored | oob`; termination penalty only on `fall`

## Notes
- qpos: `[0:7]` robot free, `[7:19]` legs, `[19:26]` ball free.
- Asymmetric actor-critic (see [config.py](config.md)).
