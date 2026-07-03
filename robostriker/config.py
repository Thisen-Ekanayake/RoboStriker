"""Brax PPO config for the Go2 football env (tuned to fit an 8 GB laptop GPU).

Asymmetric actor-critic: the policy sees the noisy `state`, the value function the
`privileged_state` (true velocities, ball state, latency, contacts).
"""

from ml_collections import config_dict


def brax_ppo_config() -> config_dict.ConfigDict:
    return config_dict.create(
        num_timesteps=150_000_000,
        num_evals=10,
        reward_scaling=1.0,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        num_envs=4096,       # power of two; drop to 2048/1024 for less VRAM
        batch_size=256,
        max_grad_norm=1.0,
        network_factory=config_dict.create(
            policy_hidden_layer_sizes=(512, 256, 128),
            value_hidden_layer_sizes=(512, 256, 128),
            policy_obs_key="state",
            value_obs_key="privileged_state",
        ),
        num_resets_per_eval=10,
    )
