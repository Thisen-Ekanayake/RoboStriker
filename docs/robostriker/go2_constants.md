# robostriker/go2_constants.py

Names, paths, and field geometry shared across the env.

## Paths
| Name | Value |
| --- | --- |
| `XML_DIR` | `robostriker/xmls` |
| `FEETONLY_XML` | `go2_mjx_feetonly.xml` |
| `SCENE_FOOTBALL_XML` | `scene_football.xml` |
| `MENAGERIE_GO2` | `unitree_go2` (mesh dir) |

## Bodies / sites / geoms
| Name | Value |
| --- | --- |
| `ROOT_BODY` | `base` |
| `FEET_SITES` | `FR_foot, FL_foot, RR_foot, RL_foot` |
| `FEET_GEOMS` | `FR, FL, RR, RL` |
| `BALL_BODY` / `BALL_GEOM` | `ball` |
| `FLOOR_GEOM` | `floor` |

## Sensors
IMU: `upvector, forwardvector, gyro, accelerometer, local_linvel, global_linvel, global_angvel, global_position, orientation`.
Per-foot: `<site>_global_linvel`. Ball: `ball_pos, ball_linvel`.

## Field / goal geometry (match `scene_football.xml`)
| Const | Value | Meaning |
| --- | --- | --- |
| `GOAL_X` | 3.0 | target goal plane (+x) |
| `GOAL_HALF_WIDTH` | 0.75 | goal mouth half-width (y) |
| `GOAL_HEIGHT` | 0.55 | crossbar height |
| `FIELD_HALF_X / Y` | 4.0 / 2.5 | out-of-bounds |
| `BALL_RADIUS` | 0.11 | ball rest height |
