"""Domain randomization for the Go2 football env (proposal Gap 1 & Gap 4).

Randomizes, per parallel environment:
  * floor friction        mu ~ U(0.3, 1.2)
  * ball friction (drag)  ~ U(0.4, 1.2)          (carpet vs. tile)
  * ball contact stiffness (solref time-const)   (Gap 4: contact physics)
  * link masses           * U(0.85, 1.15)        (+/-15%)
  * torso added mass      + U(-1.0, 1.0) kg
  * motor strength        * U(0.9, 1.1)          (+/-10%, Gap: actuator scaling)
  * joint friction/armature, CoM and qpos0 jitter

Geom / body ids are bound via functools.partial from the env's mj_model, because
the domain randomizer only receives the (name-less) mjx.Model at train time.
"""

import jax


def domain_randomize(
    model,
    rng: jax.Array,
    *,
    floor_geom_id: int,
    ball_geom_id: int,
    torso_body_id: int,
):
    @jax.vmap
    def rand_dynamics(rng):
        # Floor friction: U(0.3, 1.2).
        rng, key = jax.random.split(rng)
        geom_friction = model.geom_friction.at[floor_geom_id, 0].set(
            jax.random.uniform(key, minval=0.3, maxval=1.2)
        )
        # Ball friction (surface drag): U(0.4, 1.2).
        rng, key = jax.random.split(rng)
        geom_friction = geom_friction.at[ball_geom_id, 0].set(
            jax.random.uniform(key, minval=0.4, maxval=1.2)
        )

        # Ball contact stiffness (Gap 4): solref time-constant U(0.01, 0.03).
        rng, key = jax.random.split(rng)
        geom_solref = model.geom_solref.at[ball_geom_id, 0].set(
            jax.random.uniform(key, minval=0.01, maxval=0.03)
        )

        # Scale leg static friction: * U(0.9, 1.1).
        rng, key = jax.random.split(rng)
        dof_frictionloss = model.dof_frictionloss.at[6:18].set(
            model.dof_frictionloss[6:18]
            * jax.random.uniform(key, (12,), minval=0.9, maxval=1.1)
        )

        # Scale leg armature: * U(1.0, 1.05).
        rng, key = jax.random.split(rng)
        dof_armature = model.dof_armature.at[6:18].set(
            model.dof_armature[6:18]
            * jax.random.uniform(key, (12,), minval=1.0, maxval=1.05)
        )

        # Jitter torso CoM: + U(-0.05, 0.05).
        rng, key = jax.random.split(rng)
        body_ipos = model.body_ipos.at[torso_body_id].set(
            model.body_ipos[torso_body_id]
            + jax.random.uniform(key, (3,), minval=-0.05, maxval=0.05)
        )

        # Scale all link masses: * U(0.85, 1.15) (+/-15%).
        rng, key = jax.random.split(rng)
        body_mass = model.body_mass * jax.random.uniform(
            key, (model.nbody,), minval=0.85, maxval=1.15
        )
        # Add torso payload: + U(-1.0, 1.0) kg.
        rng, key = jax.random.split(rng)
        body_mass = body_mass.at[torso_body_id].add(
            jax.random.uniform(key, minval=-1.0, maxval=1.0)
        )

        # Motor strength: scale actuator gains by U(0.9, 1.1) (+/-10%).
        rng, key = jax.random.split(rng)
        gain_scale = jax.random.uniform(
            key, (model.nu,), minval=0.9, maxval=1.1
        )
        actuator_gainprm = model.actuator_gainprm.at[:, 0].set(
            model.actuator_gainprm[:, 0] * gain_scale
        )
        actuator_biasprm = model.actuator_biasprm.at[:, 1].set(
            model.actuator_biasprm[:, 1] * gain_scale
        )

        # Jitter default joint pose: + U(-0.05, 0.05).
        rng, key = jax.random.split(rng)
        qpos0 = model.qpos0.at[7:19].set(
            model.qpos0[7:19]
            + jax.random.uniform(key, (12,), minval=-0.05, maxval=0.05)
        )

        return (
            geom_friction,
            geom_solref,
            dof_frictionloss,
            dof_armature,
            body_ipos,
            body_mass,
            actuator_gainprm,
            actuator_biasprm,
            qpos0,
        )

    (
        geom_friction,
        geom_solref,
        dof_frictionloss,
        dof_armature,
        body_ipos,
        body_mass,
        actuator_gainprm,
        actuator_biasprm,
        qpos0,
    ) = rand_dynamics(rng)

    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({
        "geom_friction": 0,
        "geom_solref": 0,
        "dof_frictionloss": 0,
        "dof_armature": 0,
        "body_ipos": 0,
        "body_mass": 0,
        "actuator_gainprm": 0,
        "actuator_biasprm": 0,
        "qpos0": 0,
    })

    model = model.tree_replace({
        "geom_friction": geom_friction,
        "geom_solref": geom_solref,
        "dof_frictionloss": dof_frictionloss,
        "dof_armature": dof_armature,
        "body_ipos": body_ipos,
        "body_mass": body_mass,
        "actuator_gainprm": actuator_gainprm,
        "actuator_biasprm": actuator_biasprm,
        "qpos0": qpos0,
    })
    return model, in_axes
