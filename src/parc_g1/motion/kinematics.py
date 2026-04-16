from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np

from parc_g1.motion.io import MSMotionData
from parc_g1.robot.g1 import G1Description, get_g1_description


@dataclass(frozen=True)
class ReferenceMotion:
  joint_pos: np.ndarray
  joint_vel: np.ndarray
  body_pos_w: np.ndarray
  body_quat_w: np.ndarray
  body_lin_vel_w: np.ndarray
  body_ang_vel_w: np.ndarray
  fps: int
  loop_mode: str


def _normalize_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
  norm = np.linalg.norm(quat_wxyz, axis=-1, keepdims=True)
  norm = np.clip(norm, 1e-8, None)
  return quat_wxyz / norm


def xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
  quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64)
  return quat_xyzw[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
  quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64)
  return quat_wxyz[..., [1, 2, 3, 0]]


def quat_inv(quat_wxyz: np.ndarray) -> np.ndarray:
  quat = quat_wxyz.copy()
  quat[..., 1:] *= -1.0
  return quat


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
  w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
  return np.stack(
    (
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ),
    axis=-1,
  )


def quat_to_rotvec(quat_wxyz: np.ndarray) -> np.ndarray:
  quat_wxyz = _normalize_quat_wxyz(quat_wxyz)
  if quat_wxyz[..., 0] < 0.0:
    quat_wxyz = -quat_wxyz
  xyz = quat_wxyz[..., 1:]
  sin_half = np.linalg.norm(xyz)
  if sin_half < 1e-8:
    return np.zeros(3, dtype=np.float64)
  axis = xyz / sin_half
  angle = 2.0 * np.arctan2(sin_half, quat_wxyz[..., 0])
  return axis * angle


def finite_difference(values: np.ndarray, fps: int) -> np.ndarray:
  vel = np.zeros_like(values, dtype=np.float64)
  if len(values) <= 1:
    return vel
  vel[:-1] = (values[1:] - values[:-1]) * fps
  vel[-1] = vel[-2]
  return vel


def angular_velocity_from_quats(quats_wxyz: np.ndarray, fps: int) -> np.ndarray:
  ang_vel = np.zeros((quats_wxyz.shape[0], 3), dtype=np.float64)
  if quats_wxyz.shape[0] <= 1:
    return ang_vel
  for idx in range(quats_wxyz.shape[0] - 1):
    delta = quat_mul(quats_wxyz[idx + 1], quat_inv(quats_wxyz[idx]))
    ang_vel[idx] = quat_to_rotvec(delta) * fps
  ang_vel[-1] = ang_vel[-2]
  return ang_vel


def body_angular_velocity_from_quats(quats_wxyz: np.ndarray, fps: int) -> np.ndarray:
  ang_vel = np.zeros((quats_wxyz.shape[0], quats_wxyz.shape[1], 3), dtype=np.float64)
  if quats_wxyz.shape[0] <= 1:
    return ang_vel
  for idx in range(quats_wxyz.shape[0] - 1):
    for body_idx in range(quats_wxyz.shape[1]):
      delta = quat_mul(
        quats_wxyz[idx + 1, body_idx],
        quat_inv(quats_wxyz[idx, body_idx]),
      )
      ang_vel[idx, body_idx] = quat_to_rotvec(delta) * fps
  ang_vel[-1] = ang_vel[-2]
  return ang_vel


@lru_cache(maxsize=1)
def _body_name_to_id() -> dict[str, int]:
  desc = get_g1_description()
  return {name: idx for idx, name in enumerate(desc.body_names)}


def hinge_angle_from_local_quat(
  quat_xyzw: np.ndarray,
  axis: np.ndarray,
) -> float:
  quat = _normalize_quat_wxyz(xyzw_to_wxyz(quat_xyzw))
  axis = np.asarray(axis, dtype=np.float64)
  axis = axis / np.clip(np.linalg.norm(axis), 1e-8, None)
  sin_half = np.dot(quat[1:], axis)
  return float(2.0 * np.arctan2(sin_half, quat[0]))


def joint_angles_to_quats_xyzw(
  joint_angles: np.ndarray,
  axes: np.ndarray,
) -> np.ndarray:
  joint_angles = np.asarray(joint_angles, dtype=np.float64)
  axes = np.asarray(axes, dtype=np.float64)
  axes = axes / np.clip(np.linalg.norm(axes, axis=-1, keepdims=True), 1e-8, None)
  half = joint_angles / 2.0
  sin_half = np.sin(half)[..., None]
  quat_wxyz = np.concatenate(
    [np.cos(half)[..., None], axes[None, :, :] * sin_half],
    axis=-1,
  )
  return wxyz_to_xyzw(quat_wxyz)


def convert_motion_to_reference(
  motion_data: MSMotionData,
  *,
  body_names: tuple[str, ...],
  description: G1Description | None = None,
) -> ReferenceMotion:
  desc = description or get_g1_description()
  model = mujoco.MjModel.from_xml_path(str(desc.xml_path))
  data = mujoco.MjData(model)

  root_pos = np.asarray(motion_data.root_pos, dtype=np.float64)
  root_rot_wxyz = _normalize_quat_wxyz(xyzw_to_wxyz(motion_data.root_rot))
  joint_rot = np.asarray(motion_data.joint_rot, dtype=np.float64)

  if joint_rot.shape[1] != desc.num_actuated_joints:
    raise ValueError(
      f"Expected {desc.num_actuated_joints} joint quaternions, got {joint_rot.shape[1]}"
    )

  num_frames = root_pos.shape[0]
  joint_pos = np.zeros((num_frames, desc.num_actuated_joints), dtype=np.float64)
  body_pos_w = np.zeros((num_frames, len(body_names), 3), dtype=np.float64)
  body_quat_w = np.zeros((num_frames, len(body_names), 4), dtype=np.float64)

  body_ids = [_body_name_to_id()[name] for name in body_names]

  for frame_idx in range(num_frames):
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0:3] = root_pos[frame_idx]
    data.qpos[3:7] = root_rot_wxyz[frame_idx]

    for joint_idx, axis in enumerate(desc.joint_axes):
      angle = hinge_angle_from_local_quat(joint_rot[frame_idx, joint_idx], axis)
      joint_pos[frame_idx, joint_idx] = angle
      data.qpos[desc.joint_qposadr[joint_idx]] = angle

    mujoco.mj_forward(model, data)
    body_pos_w[frame_idx] = data.xpos[body_ids]
    body_quat_w[frame_idx] = data.xquat[body_ids]

  joint_vel = finite_difference(joint_pos, motion_data.fps)
  body_lin_vel_w = finite_difference(body_pos_w, motion_data.fps)
  body_ang_vel_w = body_angular_velocity_from_quats(body_quat_w, motion_data.fps)

  return ReferenceMotion(
    joint_pos=joint_pos.astype(np.float32),
    joint_vel=joint_vel.astype(np.float32),
    body_pos_w=body_pos_w.astype(np.float32),
    body_quat_w=body_quat_w.astype(np.float32),
    body_lin_vel_w=body_lin_vel_w.astype(np.float32),
    body_ang_vel_w=body_ang_vel_w.astype(np.float32),
    fps=int(motion_data.fps),
    loop_mode=motion_data.loop_mode,
  )
