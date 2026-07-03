"""Unitree Go2 football constants (paths, body/site/geom/sensor names)."""

from pathlib import Path

# Package-local xml directory (robostriker/xmls).
XML_DIR = Path(__file__).resolve().parent / "xmls"
FEETONLY_XML = XML_DIR / "go2_mjx_feetonly.xml"
SCENE_FOOTBALL_XML = XML_DIR / "scene_football.xml"

# Menagerie sub-dir holding the Go2 meshes (resolved against MENAGERIE_PATH).
MENAGERIE_GO2 = "unitree_go2"

ROOT_BODY = "base"

# Feet: keep the FR, FL, RR, RL ordering used by the Playground Go1 envs.
FEET_SITES = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
FEET_GEOMS = ["FR", "FL", "RR", "RL"]
FEET_POS_SENSOR = [f"{s}_global_linvel" for s in FEET_SITES]  # unused placeholder

# IMU / body sensors (defined in go2_mjx_feetonly.xml).
UPVECTOR_SENSOR = "upvector"
FORWARDVECTOR_SENSOR = "forwardvector"
GLOBAL_LINVEL_SENSOR = "global_linvel"
GLOBAL_ANGVEL_SENSOR = "global_angvel"
LOCAL_LINVEL_SENSOR = "local_linvel"
ACCELEROMETER_SENSOR = "accelerometer"
GYRO_SENSOR = "gyro"
GLOBAL_POSITION_SENSOR = "global_position"
ORIENTATION_SENSOR = "orientation"

# Per-foot sensors.
FEET_LINVEL_SENSORS = [f"{s}_global_linvel" for s in FEET_SITES]

# Ball sensors (defined in scene_football.xml).
BALL_POS_SENSOR = "ball_pos"
BALL_LINVEL_SENSOR = "ball_linvel"
BALL_GEOM = "ball"
BALL_BODY = "ball"
FLOOR_GEOM = "floor"

# Field / goal geometry (must match scene_football.xml).
GOAL_X = 3.0            # target goal plane (+x)
GOAL_HALF_WIDTH = 0.75  # goal mouth half-width in y
GOAL_HEIGHT = 0.55      # crossbar height
FIELD_HALF_X = 4.0      # out-of-bounds in x
FIELD_HALF_Y = 2.5      # out-of-bounds in y
BALL_RADIUS = 0.11
