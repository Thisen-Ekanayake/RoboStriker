# robostriker/randomize.py

Domain randomization applied per parallel env at train time (proposal G1 & G4). Wired into PPO via `randomization_fn`.

## `domain_randomize(model, rng, *, floor_geom_id, ball_geom_id, torso_body_id)`
- `@jax.vmap` over the rng batch → returns `(batched_model, in_axes)`.
- ids bound by [`make_domain_randomizer(env)`](init.md).

## Randomized fields
| Field | Range | Proposal |
| --- | --- | --- |
| floor friction | U(0.3, 1.2) | G1 friction |
| ball friction | U(0.4, 1.2) | G4 surface drag |
| ball `solref[0]` | U(0.01, 0.03) | G4 contact stiffness (carpet vs tile) |
| leg frictionloss | ×U(0.9, 1.1) | G1 |
| leg armature | ×U(1.0, 1.05) | G1 |
| torso CoM (`body_ipos`) | +U(-0.05, 0.05) | G1 |
| all masses | ×U(0.85, 1.15) | G1 ±15% |
| torso payload | +U(-1, 1) kg | G1 |
| actuator gain/bias | ×U(0.9, 1.1) | G1 motor strength ±10% |
| `qpos0` legs | +U(-0.05, 0.05) | pose jitter |

## Notes
- In-env randomization (latency, pushes, ball spawn, obs noise) is separate — see [football.py](football.md).
- Disable with `train_football.py --no-domain-rand`.
