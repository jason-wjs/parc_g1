from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML


@dataclass(frozen=True)
class G1Description:
  xml_path: Path
  anchor_body_name: str
  tracked_body_names: tuple[str, ...]
  ee_body_names: tuple[str, ...]
  joint_names: tuple[str, ...]
  joint_axes: np.ndarray
  joint_qposadr: np.ndarray
  body_names: tuple[str, ...]
  num_actuated_joints: int


@lru_cache(maxsize=1)
def get_g1_description() -> G1Description:
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  joint_names = tuple(
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    for i in range(1, model.njnt)
  )
  body_names = tuple(
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    for i in range(1, model.nbody)
  )
  return G1Description(
    xml_path=G1_XML,
    anchor_body_name="torso_link",
    tracked_body_names=(
      "pelvis",
      "left_hip_roll_link",
      "left_knee_link",
      "left_ankle_roll_link",
      "right_hip_roll_link",
      "right_knee_link",
      "right_ankle_roll_link",
      "torso_link",
      "left_shoulder_roll_link",
      "left_elbow_link",
      "left_wrist_yaw_link",
      "right_shoulder_roll_link",
      "right_elbow_link",
      "right_wrist_yaw_link",
    ),
    ee_body_names=(
      "left_ankle_roll_link",
      "right_ankle_roll_link",
      "left_wrist_yaw_link",
      "right_wrist_yaw_link",
    ),
    joint_names=joint_names,
    joint_axes=np.asarray(model.jnt_axis[1:], dtype=np.float64).copy(),
    joint_qposadr=np.asarray(model.jnt_qposadr[1:], dtype=np.int64).copy(),
    body_names=body_names,
    num_actuated_joints=model.njnt - 1,
  )


def get_g1_action_scale() -> dict[str, float]:
  return dict(G1_ACTION_SCALE)


def make_g1_robot_cfg():
  return get_g1_robot_cfg()

