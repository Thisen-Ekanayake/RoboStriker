# robostriker/config.py

`brax_ppo_config()` — PPO hyperparameters for `Go2Football` (tuned for 8 GB).

## Values
| Param | Value |
| --- | --- |
| `num_timesteps` | 150M |
| `num_envs` | 4096 (drop to 2048/1024 for less VRAM) |
| `episode_length` | 1000 |
| `unroll_length` | 20 |
| `batch_size` | 256 |
| `num_minibatches` | 32 |
| `num_updates_per_batch` | 4 |
| `discounting` | 0.97 |
| `learning_rate` | 3e-4 |
| `entropy_cost` | 1e-2 |
| `num_evals` | 10 |
| `normalize_observations` | true |

## Network (asymmetric actor-critic)
| | Hidden | Obs key |
| --- | --- | --- |
| policy | (512, 256, 128) | `state` |
| value | (512, 256, 128) | `privileged_state` |

## Notes
- `--num-envs` / `--num-timesteps` / `--quick` in [train_football.py](../scripts/train_football.md) override these.
