# robostriker/ (package overview)

Custom **Go2Football** MJX environment, registered into MuJoCo Playground.

## Files
| File | Role |
| --- | --- |
| [`__init__.py`](init.md) | register env, expose API, build randomizer |
| [`go2_constants.py`](go2_constants.md) | names, paths, field/goal geometry |
| [`go2_base.py`](go2_base.md) | `Go2Env` — model load, PD gains, sensor accessors |
| [`football.py`](football.md) | `Football` — reset/step/obs/reward/termination |
| [`randomize.py`](randomize.md) | domain randomization (PPO-side) |
| [`config.py`](config.md) | brax PPO hyperparameters |
| [`xmls/`](xmls/scene_football.md) | MJCF model + scene |

## Data flow
```
register() ─► registry.load("Go2Football") ─► Football(Go2Env)
                                                 │ reset/step
                       train_football.py ── PPO ─┤ obs: state(65) / privileged(144)
                       make_domain_randomizer ───┘ randomization_fn
```

## Load
```python
import robostriker; robostriker.register()
from mujoco_playground import registry
env = registry.load("Go2Football")
```
