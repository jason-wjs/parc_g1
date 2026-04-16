from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg

from parc_g1.motion_tracker.tasks.parc_tracking.commands import ParcMotionCommandCfg
from parc_g1.robot.g1 import get_g1_description


def parc_g1_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_tracking_env_cfg(
    has_state_estimation=has_state_estimation,
    play=play,
  )
  desc = get_g1_description()

  base_motion = cfg.commands["motion"]
  assert isinstance(base_motion, MotionCommandCfg)

  cfg.commands["motion"] = ParcMotionCommandCfg(
    entity_name=base_motion.entity_name,
    resampling_time_range=base_motion.resampling_time_range,
    debug_vis=base_motion.debug_vis,
    pose_range={} if play else dict(base_motion.pose_range),
    velocity_range={} if play else dict(base_motion.velocity_range),
    joint_position_range=base_motion.joint_position_range,
    motion_file="",
    anchor_body_name=desc.anchor_body_name,
    body_names=desc.tracked_body_names,
    sampling_mode="start" if play else "uniform",
    viz=base_motion.viz,
  )
  return cfg

