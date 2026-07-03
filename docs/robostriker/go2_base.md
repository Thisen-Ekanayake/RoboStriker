# robostriker/go2_base.py

`Go2Env` base class — loads the model, sets PD gains, exposes sensor accessors. Mirrors Playground's Go1 base.

## `get_assets()`
Collects scene XMLs + Go2 meshes keyed by basename (scene xmls, menagerie `unitree_go2` xml + `assets/`).

## `Go2Env(mjx_env.MjxEnv)`
Constructor (`xml_path`, `config`, `config_overrides`):
- builds `MjModel` from XML string + assets dict
- `opt.timestep = sim_dt`
- PD gains on the affine actuators: `gainprm[:,0]=Kp`, `biasprm[:,1]=-Kp`, `dof_damping[6:18]=Kd`
- offscreen framebuffer 3840×2160 (enables HD render)
- `mjx.put_model(impl=config.impl)`
- caches imu site id + feet-floor contact sensor ids

## Sensor accessors
`get_upvector, get_forwardvector, get_gravity, get_global_linvel, get_global_angvel, get_local_linvel, get_accelerometer, get_gyro, get_global_position, get_ball_pos, get_ball_linvel`.

## Properties
`xml_path, action_size (=nu=12), mj_model, mjx_model`.

## Notes
- `get_gravity` = imu-site rotation · `[0,0,-1]` (gravity in body frame).
- Subclassed by [`Football`](football.md).
