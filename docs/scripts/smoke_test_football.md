# scripts/smoke_test_football.py

Build and step the **Go2 football** env — proves the custom MJCF + env class work.

**Usage:** `python scripts/smoke_test_football.py [--steps 20]`

## Does
1. `robostriker.register()` → registers `Go2Football`.
2. Loads env, prints `action_size`, `nq/nv/ngeom`, obs shapes.
3. Steps with random actions; prints reward, done, scored, ball xy.

## Expected
- `action_size = 12`, `nq/nv = 26/24`.
- obs: `state (65,)`, `privileged_state (144,)`.

## Notes
- Adds repo root to `sys.path` to import `robostriker`.
