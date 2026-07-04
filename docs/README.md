# RoboStriker — Documentation

Per-file reference docs for the RoboStriker MJX simulation (Unitree Go2 football).
Layout mirrors the code.

## Quick start
```bash
source env.sh
python scripts/check_gpu.py                 # GPU visible to JAX?
python scripts/smoke_test_football.py       # build + step the Go2 football env
python scripts/train_football.py --quick    # short PPO run (+ 1080p eval.mp4)
```

## Index

### Setup
- [env.sh](setup/env-sh.md) — activate venv + GPU/render env vars
- [requirements.txt](setup/requirements.md) — pinned dependencies

### Scripts
- [_jax_compat.py](scripts/jax_compat.md) — brax↔jax shim
- [check_gpu.py](scripts/check_gpu.md) — GPU visibility check
- [smoke_test.py](scripts/smoke_test.md) — step a built-in Go1 env
- [train_locomotion.py](scripts/train_locomotion.md) — Go1 locomotion PPO (base pipeline)
- [smoke_test_football.py](scripts/smoke_test_football.md) — step the Go2 football env
- [train_football.py](scripts/train_football.md) — Go2 football PPO + domain randomization
- [render_policy.py](scripts/render_policy.md) — re-render a checkpoint to HD video
- [play_football.py](scripts/play_football.md) — live interactive viewer (drag, push, scenarios)
- [play_locomotion.py](scripts/play_locomotion.md) — WASD teleop for the joystick policy
- [eval_scenarios.py](scripts/eval_scenarios.md) — batch scenario evaluation → table + JSON

### `robostriker/` package
- [package](robostriker/package.md) — overview + data flow
- [__init__.py](robostriker/init.md) — registration + public API
- [go2_constants.py](robostriker/go2_constants.md) — names, paths, field geometry
- [go2_base.py](robostriker/go2_base.md) — `Go2Env` base (model load, sensors)
- [football.py](robostriker/football.md) — `Football` task (reset/step/obs/reward)
- [randomize.py](robostriker/randomize.md) — domain randomization
- [config.py](robostriker/config.md) — brax PPO hyperparameters
- [scenarios.py](robostriker/scenarios.md) — named start-state scenarios (`scenarios/*.yaml`)

### Interactivity
- [interactivity.md](interactivity.md) — roadmap: viewer, teleop, unitree_mujoco, telemetry
- [interactivity-plan.md](interactivity-plan.md) — implementation plan + design decisions

### Models (`robostriker/xmls/`)
- [go2_mjx_feetonly.xml](robostriker/xmls/go2_mjx_feetonly.md) — Go2 robot MJCF
- [scene_football.xml](robostriker/xmls/scene_football.md) — pitch + ball + goals

## Proposal gap → code map
| Gap | Where |
| --- | --- |
| Go2 + ball + goals | `xmls/go2_mjx_feetonly.xml`, `scene_football.xml` |
| G1 domain randomization | `randomize.py` |
| G1 external pushes | `football.py:_maybe_push` |
| G2 actuator latency + action history | `football.py` (`action_buffer`, obs) |
| G3 energy penalty | `football.py:_cost_energy` |
| G4 ball contact randomization | `randomize.py` |
| G5 hierarchical reward + termination | `football.py:_get_reward`, `_get_termination` |
