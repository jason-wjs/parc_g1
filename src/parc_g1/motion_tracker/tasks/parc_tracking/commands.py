from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from mjlab.managers import CommandTerm
from mjlab.tasks.tracking.mdp.commands import MotionCommandCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
  sample_uniform,
  yaw_quat,
)

from parc_g1.motion_tracker.dataset_adapter import PairedDatasetAdapter


class ParcMotionCommand(CommandTerm):
  cfg: "ParcMotionCommandCfg"

  def __init__(self, cfg: "ParcMotionCommandCfg", env):
    if not cfg.motion_file:
      raise ValueError("ParcMotionCommandCfg.motion_file must point to a motions.yaml or .pkl file.")

    super().__init__(cfg, env)
    self.robot = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
    self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
      dtype=torch.long,
      device=self.device,
    )

    adapter = PairedDatasetAdapter(cfg.motion_file)
    library = adapter.build_motion_library(body_names=cfg.body_names)
    self.motion_names = library.names
    self.motion_name_to_index = {
      name: idx for idx, name in enumerate(self.motion_names)
    }

    self.motion_weights = torch.tensor(
      library.weights, dtype=torch.float32, device=self.device
    )
    self.motion_num_frames = torch.tensor(
      library.num_frames, dtype=torch.long, device=self.device
    )
    self.motion_joint_pos = torch.tensor(
      library.joint_pos, dtype=torch.float32, device=self.device
    )
    self.motion_joint_vel = torch.tensor(
      library.joint_vel, dtype=torch.float32, device=self.device
    )
    self.motion_body_pos = torch.tensor(
      library.body_pos_w, dtype=torch.float32, device=self.device
    )
    self.motion_body_quat = torch.tensor(
      library.body_quat_w, dtype=torch.float32, device=self.device
    )
    self.motion_body_lin_vel = torch.tensor(
      library.body_lin_vel_w, dtype=torch.float32, device=self.device
    )
    self.motion_body_ang_vel = torch.tensor(
      library.body_ang_vel_w, dtype=torch.float32, device=self.device
    )

    self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.body_pos_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 3, device=self.device
    )
    self.body_quat_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 4, device=self.device
    )
    self.body_quat_relative_w[..., 0] = 1.0

    self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_lin_vel"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["error_anchor_ang_vel"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

  def _current_motion(self, tensor: torch.Tensor) -> torch.Tensor:
    return tensor[self.motion_ids, self.time_steps]

  @property
  def command(self) -> torch.Tensor:
    return torch.cat([self.joint_pos, self.joint_vel], dim=1)

  @property
  def joint_pos(self) -> torch.Tensor:
    return self._current_motion(self.motion_joint_pos)

  @property
  def joint_vel(self) -> torch.Tensor:
    return self._current_motion(self.motion_joint_vel)

  @property
  def body_pos_w(self) -> torch.Tensor:
    return self._current_motion(self.motion_body_pos) + self._env.scene.env_origins[:, None, :]

  @property
  def body_quat_w(self) -> torch.Tensor:
    return self._current_motion(self.motion_body_quat)

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return self._current_motion(self.motion_body_lin_vel)

  @property
  def body_ang_vel_w(self) -> torch.Tensor:
    return self._current_motion(self.motion_body_ang_vel)

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return self.body_pos_w[:, self.motion_anchor_body_index]

  @property
  def anchor_quat_w(self) -> torch.Tensor:
    return self.body_quat_w[:, self.motion_anchor_body_index]

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return self.body_lin_vel_w[:, self.motion_anchor_body_index]

  @property
  def anchor_ang_vel_w(self) -> torch.Tensor:
    return self.body_ang_vel_w[:, self.motion_anchor_body_index]

  @property
  def robot_joint_pos(self) -> torch.Tensor:
    return self.robot.data.joint_pos

  @property
  def robot_joint_vel(self) -> torch.Tensor:
    return self.robot.data.joint_vel

  @property
  def robot_body_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.body_indexes]

  @property
  def robot_body_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.body_indexes]

  @property
  def robot_body_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

  @property
  def robot_body_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

  @property
  def robot_anchor_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

  def _select_motion_ids(self, env_ids: torch.Tensor) -> torch.Tensor:
    if self.cfg.motion_id is not None:
      if not 0 <= self.cfg.motion_id < len(self.motion_names):
        raise IndexError(f"motion_id out of range: {self.cfg.motion_id}")
      return torch.full_like(env_ids, self.cfg.motion_id)
    if self.cfg.motion_name is not None:
      if self.cfg.motion_name not in self.motion_name_to_index:
        raise KeyError(f"Unknown motion_name: {self.cfg.motion_name}")
      return torch.full_like(env_ids, self.motion_name_to_index[self.cfg.motion_name])
    return torch.multinomial(self.motion_weights, len(env_ids), replacement=True)

  def _write_reference_state_to_sim(
    self,
    env_ids: torch.Tensor,
    root_pos: torch.Tensor,
    root_ori: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> None:
    soft_limits = self.robot.data.soft_joint_pos_limits[env_ids]
    joint_pos = torch.clip(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])
    self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    self.robot.reset(env_ids=env_ids)

  def _update_metrics(self):
    self.metrics["error_anchor_pos"] = torch.norm(
      self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
    )
    self.metrics["error_anchor_rot"] = quat_error_magnitude(
      self.anchor_quat_w, self.robot_anchor_quat_w
    )
    self.metrics["error_anchor_lin_vel"] = torch.norm(
      self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
    )
    self.metrics["error_anchor_ang_vel"] = torch.norm(
      self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
    )
    self.metrics["error_body_pos"] = torch.norm(
      self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
    ).mean(dim=-1)
    self.metrics["error_body_rot"] = quat_error_magnitude(
      self.body_quat_relative_w, self.robot_body_quat_w
    ).mean(dim=-1)
    self.metrics["error_joint_pos"] = torch.norm(
      self.joint_pos - self.robot_joint_pos, dim=-1
    )
    self.metrics["error_joint_vel"] = torch.norm(
      self.joint_vel - self.robot_joint_vel, dim=-1
    )

  def _uniform_sampling(self, env_ids: torch.Tensor):
    motion_ids = self._select_motion_ids(env_ids)
    self.motion_ids[env_ids] = motion_ids
    max_steps = self.motion_num_frames[motion_ids]
    random_scale = torch.rand(len(env_ids), device=self.device)
    self.time_steps[env_ids] = torch.floor(random_scale * max_steps.float()).long()

  def _resample_command(self, env_ids: torch.Tensor):
    if len(env_ids) == 0:
      return

    if self.cfg.sampling_mode == "start":
      self.motion_ids[env_ids] = self._select_motion_ids(env_ids)
      self.time_steps[env_ids] = 0
    else:
      self._uniform_sampling(env_ids)

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    pose_ranges = torch.tensor(
      [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
      device=self.device,
    )
    pose_noise = sample_uniform(
      pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos += pose_noise[:, 0:3]
    root_ori = quat_mul(
      quat_from_euler_xyz(
        pose_noise[:, 3],
        pose_noise[:, 4],
        pose_noise[:, 5],
      ),
      root_ori,
    )

    vel_ranges = torch.tensor(
      [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
      device=self.device,
    )
    vel_noise = sample_uniform(
      vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel += vel_noise[:, :3]
    root_ang_vel += vel_noise[:, 3:]

    joint_pos = self.joint_pos[env_ids].clone()
    joint_pos += sample_uniform(
      lower=self.cfg.joint_position_range[0],
      upper=self.cfg.joint_position_range[1],
      size=joint_pos.shape,
      device=joint_pos.device,
    )

    entropy = -(self.motion_weights * (self.motion_weights + 1e-12).log()).sum()
    if len(self.motion_weights) > 1:
      entropy = entropy / torch.log(
        torch.tensor(float(len(self.motion_weights)), device=self.device)
      )
    else:
      entropy = torch.ones((), device=self.device)
    top1_prob, top1_idx = self.motion_weights.max(dim=0)
    self.metrics["sampling_entropy"][:] = entropy
    self.metrics["sampling_top1_prob"][:] = top1_prob
    self.metrics["sampling_top1_bin"][:] = top1_idx.float() / max(len(self.motion_weights), 1)

    self._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      joint_pos,
      self.joint_vel[env_ids],
    )

  def update_relative_body_poses(self) -> None:
    num_bodies = len(self.cfg.body_names)
    anchor_pos = self.anchor_pos_w[:, None, :].repeat(1, num_bodies, 1)
    anchor_quat = self.anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)
    robot_anchor_pos = self.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1)
    robot_anchor_quat = self.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)

    delta_pos = robot_anchor_pos.clone()
    delta_pos[..., 2] = anchor_pos[..., 2]
    delta_ori = yaw_quat(quat_mul(robot_anchor_quat, quat_inv(anchor_quat)))

    self.body_quat_relative_w = quat_mul(delta_ori, self.body_quat_w)
    self.body_pos_relative_w = delta_pos + quat_apply(
      delta_ori,
      self.body_pos_w - anchor_pos,
    )

  def _update_command(self):
    self.time_steps += 1
    ended = self.time_steps >= self.motion_num_frames[self.motion_ids]
    env_ids = torch.where(ended)[0]
    if env_ids.numel() > 0:
      self._resample_command(env_ids)
    self.update_relative_body_poses()

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    clipped = torch.clamp(
      torch.full((len(env_ids),), frame, dtype=torch.long, device=self.device),
      min=0,
      max=self.motion_num_frames[self.motion_ids[env_ids]] - 1,
    )
    self.time_steps[env_ids] = clipped
    self._write_reference_state_to_sim(
      env_ids,
      self.body_pos_w[env_ids, 0],
      self.body_quat_w[env_ids, 0],
      self.body_lin_vel_w[env_ids, 0],
      self.body_ang_vel_w[env_ids, 0],
      self.joint_pos[env_ids],
      self.joint_vel[env_ids],
    )


@dataclass(kw_only=True)
class ParcMotionCommandCfg(MotionCommandCfg):
  motion_id: int | None = None
  motion_name: str | None = None
  sampling_mode: Literal["adaptive", "uniform", "start"] = "uniform"
  viz: MotionCommandCfg.VizCfg = field(default_factory=MotionCommandCfg.VizCfg)

  def build(self, env):
    return ParcMotionCommand(self, env)
