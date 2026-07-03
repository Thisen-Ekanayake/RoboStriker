# scripts/render_policy.py

Re-render an HD eval video from a saved checkpoint — **no retraining**.

**Usage**
```bash
python scripts/render_policy.py                      # latest run, 1080p
python scripts/render_policy.py --run runs/Go2Football-YYYYmmdd-HHMMSS
python scripts/render_policy.py --res 720 --steps 800 --out clip.mp4
```

## Args
| Arg | Default | Note |
| --- | --- | --- |
| `--run` | latest `Go2Football-*` | run dir with `params` |
| `--res` | `1080` | `1080` / `720` / `480` |
| `--steps` | 500 | rollout length (50 fps → ~10 s) |
| `--camera` | `track` | MJCF camera name |
| `--out` | `<run>/eval_<res>p.mp4` | output path |

## Flow
1. Rebuild PPO network from `brax_ppo_config()` + `env.observation_size` (with `running_statistics.normalize`).
2. `model.load_params(<run>/params)` → deterministic policy.
3. Roll out, reset on `done`, render at chosen resolution.

## Prints
Output path, resolution, and goals scored during the clip.
