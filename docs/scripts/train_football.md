# scripts/train_football.py

Train the **Go2Football** policy with brax PPO on MJX/GPU, with domain randomization wired into PPO.

**Usage**
```bash
python scripts/train_football.py --quick            # ~3M steps, num_envs 1024
python scripts/train_football.py --num-envs 4096    # full 150M-step run (~8 GB)
```

## Args
| Arg | Default | Note |
| --- | --- | --- |
| `--num-envs` | 4096 | power of two; drop to 2048/1024 for less VRAM |
| `--num-timesteps` | 150M (config) | override |
| `--quick` | off | 3M steps, num_envs 1024, 2 evals |
| `--no-domain-rand` | off | disable PPO-side randomization |
| `--impl` | `jax` | `warp` needs `mujoco_warp` |
| `--no-video` | off | skip eval render |
| `--video-res` | `1080` | `1080` / `720` / `480` |

## Flow
1. `robostriker.register()` + `brax_ppo_config()`.
2. Load train + eval envs (`impl='jax'`).
3. `randomization_fn = robostriker.make_domain_randomizer(env)` (unless `--no-domain-rand`).
4. `ppo.train(...)` with `wrap_for_brax_training`.
5. Save checkpoint + render 1080p `eval.mp4`.

## Outputs → `runs/Go2Football-<timestamp>/`
`params`, `config.json`, `eval.mp4`.

## Notes
- In-env randomization (latency, pushes, ball placement, noise) lives in the env; PPO-side (friction/mass/motor/ball contact) in [randomize.py](../robostriker/randomize.md).
- Re-render any checkpoint to HD with [render_policy.py](render_policy.md) — no retrain.
