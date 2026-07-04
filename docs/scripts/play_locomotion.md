# scripts/play_locomotion.py

**Keyboard teleop** for a trained Playground joystick locomotion policy —
drive the quadruped around live in the MuJoCo viewer.

**Usage**
```bash
python scripts/play_locomotion.py                      # latest Go1JoystickFlatTerrain-*
python scripts/play_locomotion.py --headless --steps 200
```

## Args
| Arg | Default | Note |
| --- | --- | --- |
| `--env` | `Go1JoystickFlatTerrain` | Playground env name |
| `--run` | latest `<env>-*` | run dir with `params` |
| `--headless` | off | no window; fixed forward command, reports distance |
| `--steps` | 200 | steps in `--headless` mode |

## Keys
`W/S` vx ±0.25 · `A/D` vy ±0.25 · `Q/E` yaw ±0.25 · `X` stop · `Space` pause ·
`R` reset · `Ctrl+right-drag` apply force. Clipped to the training command
ranges (±1.5, ±0.8, ±1.2).

## How it works
The joystick env resamples `state.info["command"]` internally; `pin_command()`
overwrites it every control step and pushes `steps_until_next_cmd` out of
reach, so the keyboard command wins. Viewer mirroring and mouse-force
forwarding are the same as [play_football.py](play_football.md). The same
(vx, vy, yaw) mapping later drives the real Go2 via `unitree_sdk2py`.
