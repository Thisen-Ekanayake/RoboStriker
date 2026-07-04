# scripts/eval_scenarios.py

**Batch scenario evaluation** of a `Go2Football` checkpoint: N episodes per
preset in `scenarios/*.yaml`, outcomes classified per episode.

**Usage**
```bash
python scripts/eval_scenarios.py                       # latest run, all scenarios
python scripts/eval_scenarios.py --episodes 10 --scenario breakaway
```

## Args
| Arg | Default | Note |
| --- | --- | --- |
| `--run` | latest `Go2Football-*` | run dir with `params` |
| `--episodes` | 5 | episodes per scenario |
| `--steps` | 500 | max steps per episode (50 Hz → 10 s) |
| `--scenario` | all | filter by name substring |
| `--seed` | 0 | PRNG seed |
| `--out` | `runs/scenario-eval-<ts>.json` | results JSON |

## Output
Per scenario: `goal` / `fell` / `out_of_bounds` / `timeout` counts, goal rate,
mean time-to-goal, mean episode reward — printed as a table and written to
JSON for cross-checkpoint comparison. This is the fine-grained failure metric
from the proposal (binary success rate doesn't reveal *where* a policy fails);
outcome classification mirrors `football.py:_get_termination`.
