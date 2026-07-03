# robostriker/__init__.py

Register `Go2Football` and expose the package API.

## Constants
- `ENV_NAME = "Go2Football"`

## API
| Symbol | Purpose |
| --- | --- |
| `register()` | add `Go2Football` to Playground's locomotion registry (idempotent) |
| `make_domain_randomizer(env)` | build the brax `randomization_fn`, binding floor/ball geom ids + `base` body id |
| `Football` | task env class |
| `default_config()` | env config dict |
| `brax_ppo_config()` | PPO hyperparameters |
| `domain_randomize` | raw randomizer (bind ids via `make_domain_randomizer`) |

## Notes
- `register()` calls `locomotion.register_environment(ENV_NAME, Football, default_config)`.
- After registering, `registry.load/get_default_config/get_domain_randomizer` all work by name.
