# robostriker/xmls/scene_football.xml

Football pitch: Go2 (feet-only) + free-joint ball + two goals.

## Contents
- `<include>` [go2_mjx_feetonly.xml](go2_mjx_feetonly.md)
- **floor**: plane, `contype=1 conaffinity=0`, `condim=3`
- **goal_target** (+x, green) / **goal_own** (−x, red): visual-only posts (`contype=0 conaffinity=0`)
- **ball**: free body, sphere `size=0.11`, `mass=0.43`, `condim=6`, `contype=1 conaffinity=1`

## Sensors
- feet-floor contacts: `FR/FL/RL/RR_floor_found`
- `ball_pos`, `ball_linvel`

## Keyframe `home` (nq = 26)
| qpos | Body |
| --- | --- |
| `[0:7]` | robot free (z=0.27) |
| `[7:19]` | 12 legs (`0 0.9 -1.8` ×4) |
| `[19:26]` | ball free (x=1, z=0.11) |

## Geometry (see [go2_constants.py](../go2_constants.md))
- goal plane x = ±3.0, mouth half-width 0.75, height 0.55.
- Scoring detected geometrically (goals are non-colliding).

## Notes
- Ball collides with **floor + feet only** (not the robot body).
- Green pitch texture, skybox; shadowsize 4096.
