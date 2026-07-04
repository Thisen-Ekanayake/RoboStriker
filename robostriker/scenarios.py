"""Named start-state scenarios for the Go2 football task.

A scenario pins the episode start: robot pose, ball position, optional ball
velocity. Presets live in ``scenarios/*.yaml`` at the repo root; they are used
interactively (scripts/play_football.py hotkeys) and for batch evaluation
(scripts/eval_scenarios.py), turning failures into named, replayable initial
conditions (the proposal's "failure metrics are too coarse" gap).

qpos/qvel layout (see xmls/scene_football.xml):
    qpos[0:7]   robot free joint (xyz + wxyz quat)
    qpos[7:19]  12 leg joints
    qpos[19:26] ball free joint (xyz + wxyz quat)
    qvel[0:6]   robot free joint
    qvel[6:18]  leg joints
    qvel[18:24] ball free joint

``apply()`` rewrites a freshly reset state, so the first policy action is
computed from pre-teleport observations. The env already delays actions by
1-3 control steps (Gap 2), so one step of staleness is inside the trained
regime.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional, Tuple

import jax.numpy as jp
import numpy as np
import yaml

from robostriker import go2_constants as consts

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "scenarios"


@dataclasses.dataclass(frozen=True)
class Scenario:
    name: str
    description: str = ""
    robot_xy: Optional[Tuple[float, float]] = None   # None = keep reset value
    robot_yaw: Optional[float] = None                # rad; None = keep
    ball_xy: Optional[Tuple[float, float]] = None
    ball_vel_xy: Tuple[float, float] = (0.0, 0.0)


def _pair(d: dict, key: str) -> Optional[Tuple[float, float]]:
    v = d.get(key)
    return None if v is None else (float(v[0]), float(v[1]))


def load(path: Path | str) -> Scenario:
    raw = yaml.safe_load(Path(path).read_text())
    robot = raw.get("robot") or {}
    ball = raw.get("ball") or {}
    return Scenario(
        name=raw.get("name", Path(path).stem),
        description=raw.get("description", ""),
        robot_xy=_pair(robot, "xy"),
        robot_yaw=None if robot.get("yaw") is None else float(robot["yaw"]),
        ball_xy=_pair(ball, "xy"),
        ball_vel_xy=_pair(ball, "vel_xy") or (0.0, 0.0),
    )


def load_all(directory: Path | str = SCENARIO_DIR) -> list[Scenario]:
    return [load(p) for p in sorted(Path(directory).glob("*.yaml"))]


def apply(state, scenario: Scenario):
    """Overwrite robot pose / ball state of a freshly reset env state."""
    qpos = state.data.qpos
    qvel = state.data.qvel

    if scenario.robot_xy is not None:
        qpos = qpos.at[0:2].set(jp.array(scenario.robot_xy))
    if scenario.robot_yaw is not None:
        half = scenario.robot_yaw / 2.0
        quat = jp.array([np.cos(half), 0.0, 0.0, np.sin(half)])
        qpos = qpos.at[3:7].set(quat)
    if scenario.ball_xy is not None:
        qpos = qpos.at[19:21].set(jp.array(scenario.ball_xy))
        qpos = qpos.at[21].set(consts.BALL_RADIUS)
    qvel = qvel.at[18:20].set(jp.array(scenario.ball_vel_xy))

    # Refresh the progress-reward trackers so the first step doesn't see a
    # phantom robot->ball / ball->goal jump.
    robot_xy = qpos[0:2]
    ball_xy = qpos[19:21]
    state.info["prev_robot_to_ball"] = jp.linalg.norm(ball_xy - robot_xy)
    state.info["prev_ball_to_goal"] = jp.linalg.norm(
        state.info["goal_pos"] - ball_xy
    )

    return state.replace(data=state.data.replace(qpos=qpos, qvel=qvel))
