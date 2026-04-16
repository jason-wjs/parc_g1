from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import parc_g1_flat_tracking_env_cfg
from .rl_cfg import parc_g1_tracking_ppo_runner_cfg

register_mjlab_task(
  task_id="ParcG1-Tracking-Flat-Unitree-G1",
  env_cfg=parc_g1_flat_tracking_env_cfg(),
  play_env_cfg=parc_g1_flat_tracking_env_cfg(play=True),
  rl_cfg=parc_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="ParcG1-Tracking-Flat-Unitree-G1-No-State-Estimation",
  env_cfg=parc_g1_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=parc_g1_flat_tracking_env_cfg(
    has_state_estimation=False,
    play=True,
  ),
  rl_cfg=parc_g1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
