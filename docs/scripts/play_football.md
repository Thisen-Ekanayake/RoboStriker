# scripts/play_football.py

Run a trained `Go2Football` checkpoint **live in the MuJoCo viewer** — drag the
robot/ball with the mouse, shove the robot, jump between scenario presets.

**Usage**
```bash
python scripts/play_football.py                        # latest run
python scripts/play_football.py --scenario breakaway --speed 0.5
python scripts/play_football.py --headless --steps 200 # windowless smoke test
```

## Args
| Arg | Default | Note |
| --- | --- | --- |
| `--run` | latest `Go2Football-*` | run dir with `params` |
| `--scenario` | none | start from a preset (substring match on name) |
| `--speed` | 1.0 | real-time factor (0.5 = slow motion) |
| `--pushes` | off | keep the env's random pushes on |
| `--headless` | off | no window; smoke-test loop |
| `--steps` | 200 | steps in `--headless` mode |

## Keys
`Space` pause · `R` reset · `B` random ball teleport · `P` shove robot ·
`1-9` scenario presets · `Ctrl+right-drag` apply force to any body.

## How it works
The MJX env stays in the loop (exact training observation pipeline); a C
MuJoCo `MjData` is a display mirror for `mujoco.viewer.launch_passive`.
qpos/qvel are copied MJX→`MjData` per control step; the GUI's mouse-drag
forces (`xfrc_applied`) are copied back into the MJX state, so dragging
perturbs the real physics. Random in-env pushes are off by default (the human
is the disturbance source). Forces `MUJOCO_GL=glfw` unless `--headless`
(env.sh sets `egl`).
