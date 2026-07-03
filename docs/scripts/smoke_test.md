# scripts/smoke_test.py

Load a built-in Playground Unitree (Go1) env and step it — proves the MJX stack works.

**Usage:** `python scripts/smoke_test.py [--env Go1JoystickFlatTerrain] [--steps 5]`

## Does
1. Lists available `Go1*` envs.
2. Loads env with `impl='jax'` (default `warp` needs `mujoco_warp`).
3. JIT `reset`/`step`, prints obs shapes.
4. Steps with random actions, prints reward/done.

## Notes
- For the **Go2 football** equivalent see [smoke_test_football.py](smoke_test_football.md).
