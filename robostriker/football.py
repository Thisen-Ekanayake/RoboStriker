"""RoboStriker football task for the Unitree Go2.

A single Go2 must locate a football, dribble it toward the +x goal, and score.
The environment implements every simulation-side item from the RoboStriker
proposal (Phase I):

  * Gap 1  domain randomization (friction / mass / motor strength / ball contact,
           see randomize.py) + external push disturbances every 2-5 s (here).
  * Gap 2  actuator latency: a per-episode action-delay buffer (1-3 ctrl steps at
           50 Hz) plus an action history (last two actions) in the observation.
  * Gap 3  energy efficiency: an energy reward term sum(tau^2 * |qvel|).
  * Gap 4  ball contact physics: randomized ball restitution / friction / solref.
  * Gap 5  reward-hacking prevention: a hierarchical reward (always-on base
           locomotion terms + task terms) and fall / height-based termination.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import mjx_env

from robostriker import go2_base
from robostriker import go2_constants as consts


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,   # 50 Hz control
        sim_dt=0.004,
        episode_length=1000,
        Kp=35.0,
        Kd=0.5,
        action_repeat=1,
        action_scale=0.5,
        soft_joint_pos_limit_factor=0.95,
        height_termination=0.18,
        # Gap 2: actuator latency (control-delay buffer, in ctrl steps).
        action_delay=config_dict.create(
            enable=True,
            min_steps=1,
            max_steps=3,
        ),
        # Gap 1: external push disturbances.
        push_config=config_dict.create(
            enable=True,
            magnitude=[0.0, 1.0],       # m/s velocity kick on the base
            interval_range=[2.0, 5.0],  # seconds between pushes
        ),
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(
                joint_pos=0.03,
                joint_vel=1.5,
                gyro=0.2,
                gravity=0.05,
                linvel=0.1,
                ball_pos=0.05,
                ball_vel=0.1,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                # --- base locomotion (always active) ---
                orientation=-2.0,
                lin_vel_z=-0.5,
                ang_vel_xy=-0.05,
                pose=0.5,
                torques=-0.0002,
                action_rate=-0.01,
                energy=-0.001,      # Gap 3
                dof_pos_limits=-1.0,
                termination=-1.0,
                alive=0.5,
                feet_air_time=0.1,
                feet_slip=-0.1,
                # --- task (football) ---
                approach_ball=1.0,      # progress: robot -> ball
                ball_proximity=0.5,
                ball_to_goal=5.0,       # progress: ball -> goal
                ball_vel_to_goal=1.0,   # directed kick
                alignment=0.3,          # stand goal-side-behind the ball
                goal_scored=200.0,
            ),
            tracking_sigma=0.25,
        ),
        ball_config=config_dict.create(
            init_x=[-1.0, 2.0],
            init_y=[-1.2, 1.2],
        ),
        impl="jax",
        naconmax=4 * 8192,
        njmax=200,
    )


class Football(go2_base.Go2Env):
    """Go2 dribble-and-score football task."""

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(
            xml_path=consts.SCENE_FOOTBALL_XML.as_posix(),
            config=config,
            config_overrides=config_overrides,
        )
        self._post_init()

    def _post_init(self) -> None:
        self._init_q = jp.array(self._mj_model.keyframe("home").qpos)
        self._default_pose = jp.array(self._mj_model.keyframe("home").qpos[7:19])

        # Leg joints are model joints 1..12 (joint 0 = robot free, 13 = ball free).
        self._lowers, self._uppers = self._mj_model.jnt_range[1:13].T
        self._soft_lowers = self._lowers * self._config.soft_joint_pos_limit_factor
        self._soft_uppers = self._uppers * self._config.soft_joint_pos_limit_factor

        # Feet-floor contact sensor addresses.
        self._feet_floor_adr = np.array(
            [self._mj_model.sensor_adr[i] for i in self._feet_floor_found_sensor]
        )

        # Per-foot linear-velocity sensor addresses (3 dims each).
        foot_linvel_adr = []
        for name in consts.FEET_LINVEL_SENSORS:
            sid = self._mj_model.sensor(name).id
            adr = self._mj_model.sensor_adr[sid]
            dim = self._mj_model.sensor_dim[sid]
            foot_linvel_adr.append(list(range(adr, adr + dim)))
        self._foot_linvel_adr = jp.array(foot_linvel_adr)

        self._goal_pos = jp.array([consts.GOAL_X, 0.0])
        self._max_delay = int(self._config.action_delay.max_steps)

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array) -> mjx_env.State:
        qpos = self._init_q
        qvel = jp.zeros(self.mjx_model.nv)

        # Robot xy jitter + small yaw jitter (roughly facing the +x goal).
        rng, key = jax.random.split(rng)
        dxy = jax.random.uniform(key, (2,), minval=-0.3, maxval=0.3)
        qpos = qpos.at[0:2].set(qpos[0:2] + dxy)
        rng, key = jax.random.split(rng)
        yaw = jax.random.uniform(key, (1,), minval=-0.4, maxval=0.4)
        quat = math.axis_angle_to_quat(jp.array([0.0, 0.0, 1.0]), yaw)
        qpos = qpos.at[3:7].set(math.quat_mul(qpos[3:7], quat))

        # Ball placement.
        rng, kx, ky = jax.random.split(rng, 3)
        bx = jax.random.uniform(
            kx, minval=self._config.ball_config.init_x[0],
            maxval=self._config.ball_config.init_x[1],
        )
        by = jax.random.uniform(
            ky, minval=self._config.ball_config.init_y[0],
            maxval=self._config.ball_config.init_y[1],
        )
        qpos = qpos.at[19].set(bx)
        qpos = qpos.at[20].set(by)
        qpos = qpos.at[21].set(consts.BALL_RADIUS)

        data = mjx_env.make_data(
            self.mj_model, qpos=qpos, qvel=qvel, ctrl=self._default_pose,
            impl=self.mjx_model.impl.value,
            naconmax=self._config.naconmax, njmax=self._config.njmax,
        )
        data = mjx.forward(self.mjx_model, data)

        # Per-episode actuator latency (Gap 2).
        rng, key = jax.random.split(rng)
        action_delay = jp.where(
            self._config.action_delay.enable,
            jax.random.randint(
                key, (), self._config.action_delay.min_steps,
                self._config.action_delay.max_steps + 1,
            ),
            0,
        )

        # First push time (Gap 1).
        rng, key = jax.random.split(rng)
        steps_until_next_push = self._sample_push_interval(key)

        robot_xy = self.get_global_position(data)[:2]
        ball_xy = self.get_ball_pos(data)[:2]

        info = {
            "rng": rng,
            "goal_pos": self._goal_pos,
            "last_act": jp.zeros(self.mjx_model.nu),
            "last_last_act": jp.zeros(self.mjx_model.nu),
            "action_buffer": jp.tile(self._default_pose, (self._max_delay + 1, 1)),
            "action_delay": action_delay,
            "feet_air_time": jp.zeros(4),
            "last_contact": jp.zeros(4, dtype=bool),
            "steps_until_next_push": steps_until_next_push,
            "prev_robot_to_ball": jp.linalg.norm(ball_xy - robot_xy),
            "prev_ball_to_goal": jp.linalg.norm(self._goal_pos - ball_xy),
        }

        metrics = {}
        for k in self._config.reward_config.scales.keys():
            metrics[f"reward/{k}"] = jp.zeros(())
        metrics["scored"] = jp.zeros(())

        obs = self._get_obs(data, info)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def _sample_push_interval(self, key: jax.Array) -> jax.Array:
        t = jax.random.uniform(
            key,
            minval=self._config.push_config.interval_range[0],
            maxval=self._config.push_config.interval_range[1],
        )
        return jp.round(t / self.dt).astype(jp.int32)

    # ------------------------------------------------------------------- step
    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        data = state.data
        if self._config.push_config.enable:
            data = self._maybe_push(data, state.info)

        # Actuator latency: push the new target, apply the delayed one (Gap 2).
        motor_target = self._default_pose + action * self._config.action_scale
        buffer = jp.roll(state.info["action_buffer"], shift=1, axis=0)
        buffer = buffer.at[0].set(motor_target)
        applied_target = buffer[state.info["action_delay"]]
        state.info["action_buffer"] = buffer

        data = mjx_env.step(self.mjx_model, data, applied_target, self.n_substeps)

        contact = data.sensordata[self._feet_floor_adr] > 0
        contact_filt = contact | state.info["last_contact"]
        first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt
        state.info["feet_air_time"] += self.dt

        done, fall, scored = self._get_termination(data)
        obs = self._get_obs(data, state.info)

        rewards = self._get_reward(
            data, action, state.info, fall, scored, first_contact, contact
        )
        rewards = {
            k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
        }
        reward = jp.clip(sum(rewards.values()) * self.dt, -20.0, 20.0)

        # Bookkeeping.
        state.info["last_last_act"] = state.info["last_act"]
        state.info["last_act"] = action
        state.info["feet_air_time"] *= ~contact
        state.info["last_contact"] = contact
        robot_xy = self.get_global_position(data)[:2]
        ball_xy = self.get_ball_pos(data)[:2]
        state.info["prev_robot_to_ball"] = jp.linalg.norm(ball_xy - robot_xy)
        state.info["prev_ball_to_goal"] = jp.linalg.norm(
            state.info["goal_pos"] - ball_xy
        )

        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics["scored"] = scored.astype(jp.float32)

        done = done.astype(reward.dtype)
        return state.replace(data=data, obs=obs, reward=reward, done=done)

    def _maybe_push(self, data: mjx.Data, info: dict[str, Any]) -> mjx.Data:
        info["rng"], k1, k2, k3 = jax.random.split(info["rng"], 4)
        do_push = info["steps_until_next_push"] <= 0
        angle = jax.random.uniform(k1, minval=0.0, maxval=2.0 * jp.pi)
        mag = jax.random.uniform(
            k2,
            minval=self._config.push_config.magnitude[0],
            maxval=self._config.push_config.magnitude[1],
        )
        impulse = do_push * mag * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
        qvel = data.qvel.at[0:3].add(impulse)
        info["steps_until_next_push"] = jp.where(
            do_push,
            self._sample_push_interval(k3),
            info["steps_until_next_push"] - 1,
        )
        return data.replace(qvel=qvel)

    # ------------------------------------------------------------- termination
    def _get_termination(self, data: mjx.Data):
        up = self.get_upvector(data)
        base_z = self.get_global_position(data)[2]
        fall = (up[-1] < 0.0) | (base_z < self._config.height_termination)

        ball_pos = self.get_ball_pos(data)
        scored = (
            (ball_pos[0] > consts.GOAL_X - 0.05)
            & (jp.abs(ball_pos[1]) < consts.GOAL_HALF_WIDTH)
            & (ball_pos[2] < consts.GOAL_HEIGHT)
        )

        robot_xy = self.get_global_position(data)[:2]
        oob = (
            (jp.abs(ball_pos[0]) > consts.FIELD_HALF_X)
            | (jp.abs(ball_pos[1]) > consts.FIELD_HALF_Y)
            | (jp.abs(robot_xy[0]) > consts.FIELD_HALF_X)
            | (jp.abs(robot_xy[1]) > consts.FIELD_HALF_Y)
        )
        done = fall | scored | oob
        return done, fall, scored

    # ------------------------------------------------------------- observation
    def _get_obs(self, data: mjx.Data, info: dict[str, Any]) -> Dict[str, jax.Array]:
        def noisy(value, scale, rng):
            n = (2 * jax.random.uniform(rng, shape=value.shape) - 1)
            return value + n * self._config.noise_config.level * scale

        scales = self._config.noise_config.scales

        gyro = self.get_gyro(data)
        info["rng"], k = jax.random.split(info["rng"])
        noisy_gyro = noisy(gyro, scales.gyro, k)

        gravity = self.get_gravity(data)
        info["rng"], k = jax.random.split(info["rng"])
        noisy_gravity = noisy(gravity, scales.gravity, k)

        joint_angles = data.qpos[7:19]
        info["rng"], k = jax.random.split(info["rng"])
        noisy_joint_angles = noisy(joint_angles, scales.joint_pos, k)

        joint_vel = data.qvel[6:18]
        info["rng"], k = jax.random.split(info["rng"])
        noisy_joint_vel = noisy(joint_vel, scales.joint_vel, k)

        linvel = self.get_local_linvel(data)
        info["rng"], k = jax.random.split(info["rng"])
        noisy_linvel = noisy(linvel, scales.linvel, k)

        # Ball / goal features in the robot's heading frame.
        fwd = self.get_forwardvector(data)
        heading = jp.arctan2(fwd[1], fwd[0])
        robot_xy = self.get_global_position(data)[:2]
        ball_xy = self.get_ball_pos(data)[:2]
        ball_vel_xy = self.get_ball_linvel(data)[:2]
        goal_xy = info["goal_pos"]

        rel_ball = self._to_robot_frame(ball_xy - robot_xy, heading)
        rel_ball_vel = self._to_robot_frame(ball_vel_xy, heading)
        goal_from_ball = goal_xy - ball_xy
        goal_dir = self._to_robot_frame(goal_from_ball, heading)
        goal_dir = goal_dir / (jp.linalg.norm(goal_dir) + 1e-6)
        robot_to_ball = jp.linalg.norm(ball_xy - robot_xy)
        ball_to_goal = jp.linalg.norm(goal_from_ball)

        info["rng"], k = jax.random.split(info["rng"])
        rel_ball = noisy(rel_ball, scales.ball_pos, k)
        info["rng"], k = jax.random.split(info["rng"])
        rel_ball_vel = noisy(rel_ball_vel, scales.ball_vel, k)

        state = jp.hstack([
            noisy_linvel,                              # 3
            noisy_gyro,                                # 3
            noisy_gravity,                             # 3
            noisy_joint_angles - self._default_pose,   # 12
            noisy_joint_vel,                           # 12
            info["last_act"],                          # 12
            info["last_last_act"],                     # 12  (action history, Gap 2)
            rel_ball,                                  # 2
            rel_ball_vel,                              # 2
            goal_dir,                                  # 2
            robot_to_ball,                             # 1
            ball_to_goal,                              # 1
        ])

        accelerometer = self.get_accelerometer(data)
        angvel = self.get_global_angvel(data)
        global_linvel = self.get_global_linvel(data)
        feet_vel = data.sensordata[self._foot_linvel_adr].ravel()

        privileged_state = jp.hstack([
            state,
            gyro,                                      # 3
            accelerometer,                             # 3
            gravity,                                   # 3
            global_linvel,                             # 3
            angvel,                                    # 3
            joint_angles - self._default_pose,         # 12
            joint_vel,                                 # 12
            data.actuator_force,                       # 12
            info["last_contact"],                      # 4
            feet_vel,                                  # 12
            info["feet_air_time"],                     # 4
            self.get_ball_pos(data),                   # 3
            self.get_ball_linvel(data),                # 3
            self.get_global_position(data)[2:3],       # 1  base height
            jp.asarray(info["action_delay"]).reshape(1),  # 1
        ])

        return {"state": state, "privileged_state": privileged_state}

    @staticmethod
    def _to_robot_frame(vec_xy: jax.Array, heading: jax.Array) -> jax.Array:
        c, s = jp.cos(heading), jp.sin(heading)
        return jp.array([
            c * vec_xy[0] + s * vec_xy[1],
            -s * vec_xy[0] + c * vec_xy[1],
        ])

    # ------------------------------------------------------------------ reward
    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        fall: jax.Array,
        scored: jax.Array,
        first_contact: jax.Array,
        contact: jax.Array,
    ) -> dict[str, jax.Array]:
        robot_xy = self.get_global_position(data)[:2]
        ball_xy = self.get_ball_pos(data)[:2]
        ball_vel_xy = self.get_ball_linvel(data)[:2]
        goal_xy = info["goal_pos"]

        robot_to_ball = jp.linalg.norm(ball_xy - robot_xy)
        ball_to_goal = jp.linalg.norm(goal_xy - ball_xy)
        to_goal_dir = (goal_xy - ball_xy) / (ball_to_goal + 1e-6)
        to_ball_dir = (ball_xy - robot_xy) / (robot_to_ball + 1e-6)

        # Progress (per-step delta expressed as a rate; * dt happens in step()).
        approach = (info["prev_robot_to_ball"] - robot_to_ball) / self.dt
        ball_progress = (info["prev_ball_to_goal"] - ball_to_goal) / self.dt
        ball_vel_to_goal = jp.clip(jp.dot(ball_vel_xy, to_goal_dir), 0.0, None)
        alignment = jp.clip(jp.dot(to_ball_dir, to_goal_dir), 0.0, None)

        return {
            # base locomotion
            "orientation": jp.sum(jp.square(self.get_upvector(data)[:2])),
            "lin_vel_z": jp.square(self.get_global_linvel(data)[2]),
            "ang_vel_xy": jp.sum(jp.square(self.get_global_angvel(data)[:2])),
            "pose": self._reward_pose(data.qpos[7:19]),
            "torques": self._cost_torques(data.actuator_force),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "energy": self._cost_energy(data.qvel[6:18], data.actuator_force),
            "dof_pos_limits": self._cost_joint_pos_limits(data.qpos[7:19]),
            "termination": fall.astype(jp.float32),
            "alive": jp.float32(1.0),
            "feet_air_time": jp.sum((info["feet_air_time"] - 0.1) * first_contact),
            "feet_slip": self._cost_feet_slip(data, contact),
            # task
            "approach_ball": approach,
            "ball_proximity": jp.exp(-robot_to_ball / 0.5),
            "ball_to_goal": ball_progress,
            "ball_vel_to_goal": ball_vel_to_goal,
            "alignment": alignment,
            "goal_scored": scored.astype(jp.float32),
        }

    def _reward_pose(self, qpos: jax.Array) -> jax.Array:
        weight = jp.array([1.0, 1.0, 0.1] * 4)
        return jp.exp(-jp.sum(jp.square(qpos - self._default_pose) * weight))

    def _cost_torques(self, torques: jax.Array) -> jax.Array:
        return jp.sqrt(jp.sum(jp.square(torques))) + jp.sum(jp.abs(torques))

    def _cost_energy(self, qvel: jax.Array, qfrc: jax.Array) -> jax.Array:
        # Gap 3: sum(tau^2 * |qvel|) discourages high-energy, jerky motion.
        return jp.sum(jp.square(qfrc) * jp.abs(qvel))

    def _cost_joint_pos_limits(self, qpos: jax.Array) -> jax.Array:
        out = -jp.clip(qpos - self._soft_lowers, None, 0.0)
        out += jp.clip(qpos - self._soft_uppers, 0.0, None)
        return jp.sum(out)

    def _cost_feet_slip(self, data: mjx.Data, contact: jax.Array) -> jax.Array:
        feet_vel = data.sensordata[self._foot_linvel_adr]
        vel_xy_sq = jp.sum(jp.square(feet_vel[..., :2]), axis=-1)
        return jp.sum(vel_xy_sq * contact)
