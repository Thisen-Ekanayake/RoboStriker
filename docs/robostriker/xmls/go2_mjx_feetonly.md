# robostriker/xmls/go2_mjx_feetonly.xml

Unitree Go2 robot MJCF for MJX, adapted from Menagerie `unitree_go2/go2_mjx.xml`.

## Changes vs. stock
- **Collisions off by default** (`contype=0 conaffinity=0`); only the 4 feet collide → tiny MJX contact count.
- **Feet**: `contype=0 conaffinity=1` → collide with floor (`contype=1`) and ball (`contype=1 conaffinity=1`). Robot kicks with its legs.
- **Sensors added**: `local_linvel` (velocimeter), `upvector` (framezaxis), `forwardvector`, per-foot linvel + pos.
- **Keyframe removed** (full home pose lives in the scene).
- Meshes referenced by basename → supplied via `get_assets()`.

## Structure
- 1 free joint (base) + 12 leg joints (abduction/hip/knee × 4).
- 12 affine `general` position actuators (PD; gains overridden in [go2_base.py](../go2_base.md)).
- `imu` site on base; foot sites `FR_foot … RL_foot`.

## Collision bitmask
| Geom | contype | conaffinity |
| --- | --- | --- |
| feet | 0 | 1 |
| floor (scene) | 1 | 0 |
| ball (scene) | 1 | 1 |
| everything else | 0 | 0 |

## Used by
Included from [scene_football.xml](scene_football.md).
