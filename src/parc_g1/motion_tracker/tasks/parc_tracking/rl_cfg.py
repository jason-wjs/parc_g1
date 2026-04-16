from __future__ import annotations

from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg


def parc_g1_tracking_ppo_runner_cfg():
  cfg = unitree_g1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "parc_g1_tracking"
  return cfg

