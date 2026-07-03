"""RoboStriker: Sim-to-Real RL football environment for the Unitree Go2 (MJX).

Registers the custom `Go2Football` task into MuJoCo Playground's locomotion
registry so it can be loaded through `mujoco_playground.registry`:

    import robostriker
    robostriker.register()
    from mujoco_playground import registry
    env = registry.load("Go2Football")
"""

from mujoco_playground._src import locomotion

from robostriker.config import brax_ppo_config
from robostriker.football import Football, default_config
from robostriker.randomize import domain_randomize

ENV_NAME = "Go2Football"

__all__ = [
    "ENV_NAME",
    "Football",
    "default_config",
    "brax_ppo_config",
    "domain_randomize",
    "register",
    "make_domain_randomizer",
]

_REGISTERED = False


def register() -> None:
    """Register Go2Football with the Playground locomotion registry (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    locomotion.register_environment(ENV_NAME, Football, default_config)
    _REGISTERED = True


def make_domain_randomizer(env):
    """Build the brax `randomization_fn` bound to this env's geom/body ids."""
    import functools

    mj = env.mj_model
    return functools.partial(
        domain_randomize,
        floor_geom_id=mj.geom("floor").id,
        ball_geom_id=mj.geom("ball").id,
        torso_body_id=mj.body("base").id,
    )
