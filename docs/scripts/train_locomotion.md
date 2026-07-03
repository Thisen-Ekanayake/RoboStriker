# scripts/train_locomotion.py

Train the built-in **Go1** joystick locomotion policy with brax PPO (the base pipeline; sanity check before the football task).

**Usage**
```bash
python scripts/train_locomotion.py --quick          # ~3M steps, num_envs 1024
python scripts/train_locomotion.py --num-envs 2048  # fuller run
```

## Args
| Arg | Default | Note |
| --- | --- | --- |
| `--env` | `Go1JoystickFlatTerrain` | any Go1 joystick env |
| `--num-envs` | 2048 | power of two (1024/2048/4096) for 8 GB |
| `--num-timesteps` | config | override total steps |
| `--quick` | off | tiny end-to-end run |
| `--impl` | `jax` | `warp` needs `mujoco_warp` |
| `--no-video` | off | skip eval render |

## Outputs → `runs/<env>-<timestamp>/`
`params` (checkpoint), `config.json`, `eval.mp4`.

## Notes
- Uses `locomotion_params.brax_ppo_config(env)`; no domain randomization.
- For the project task use [train_football.py](train_football.md).
