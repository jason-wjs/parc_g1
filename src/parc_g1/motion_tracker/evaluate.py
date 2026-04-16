from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp.metrics import (
  compute_ee_orientation_error,
  compute_ee_position_error,
  compute_joint_velocity_error,
  compute_mpkpe,
  compute_root_relative_mpkpe,
)
from mjlab.utils.torch import configure_torch_backends

from parc_g1.motion_tracker.tasks import *  # noqa: F401,F403

DEFAULT_TASK_ID = "ParcG1-Tracking-Flat-Unitree-G1"


@dataclass(frozen=True)
class EvaluateConfig:
  task_id: str = DEFAULT_TASK_ID
  dataset_file: str = ""
  motion_id: int | None = None
  motion_name: str | None = None
  checkpoint_file: str = ""
  num_envs: int = 128
  device: str | None = None
  output_file: str | None = None


def run_evaluate(cfg: EvaluateConfig) -> dict[str, float]:
  if not cfg.dataset_file:
    raise ValueError("--dataset-file is required.")
  if not cfg.checkpoint_file:
    raise ValueError("--checkpoint-file is required.")

  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(cfg.task_id, play=False)
  agent_cfg = load_rl_cfg(cfg.task_id)

  motion_cfg = env_cfg.commands["motion"]
  motion_cfg.motion_file = cfg.dataset_file
  motion_cfg.motion_id = cfg.motion_id
  motion_cfg.motion_name = cfg.motion_name
  motion_cfg.sampling_mode = "start"

  env_cfg.observations["actor"].enable_corruption = False
  env_cfg.events.pop("push_robot", None)
  env_cfg.scene.num_envs = cfg.num_envs

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(cfg.task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(Path(cfg.checkpoint_file).expanduser().resolve()), map_location=device)
  policy = runner.get_inference_policy(device=device)

  command = env.unwrapped.command_manager.get_term("motion")
  ee_body_names = env_cfg.terminations["ee_body_pos"].params["body_names"]

  all_mpkpe: list[torch.Tensor] = []
  all_r_mpkpe: list[torch.Tensor] = []
  all_joint_vel_error: list[torch.Tensor] = []
  all_ee_pos_error: list[torch.Tensor] = []
  all_ee_ori_error: list[torch.Tensor] = []

  done_envs = torch.zeros(cfg.num_envs, dtype=torch.bool, device=device)
  success = torch.zeros(cfg.num_envs, dtype=torch.bool, device=device)

  obs = env.get_observations()
  env.unwrapped.command_manager.compute(dt=env.unwrapped.step_dt)

  while not done_envs.all():
    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, _ = env.step(actions)

    active = ~done_envs
    if active.any():
      all_mpkpe.append(torch.where(active, compute_mpkpe(command), 0.0))
      all_r_mpkpe.append(
        torch.where(active, compute_root_relative_mpkpe(command), 0.0)
      )
      all_joint_vel_error.append(
        torch.where(active, compute_joint_velocity_error(command), 0.0)
      )
      all_ee_pos_error.append(
        torch.where(active, compute_ee_position_error(command, ee_body_names), 0.0)
      )
      all_ee_ori_error.append(
        torch.where(active, compute_ee_orientation_error(command, ee_body_names), 0.0)
      )

    terminated = env.unwrapped.termination_manager.terminated
    truncated = env.unwrapped.termination_manager.time_outs
    newly_done = dones.bool() & ~done_envs
    if newly_done.any():
      success = success | (newly_done & truncated & ~terminated)
      done_envs = done_envs | newly_done

  stacks = [
    torch.stack(all_mpkpe, dim=0),
    torch.stack(all_r_mpkpe, dim=0),
    torch.stack(all_joint_vel_error, dim=0),
    torch.stack(all_ee_pos_error, dim=0),
    torch.stack(all_ee_ori_error, dim=0),
  ]
  active_steps = (stacks[0] != 0).sum(dim=0).float().clamp(min=1)
  means = [stack.sum(dim=0) / active_steps for stack in stacks]

  metrics = {
    "success_rate": success.float().mean().item(),
    "mpkpe": means[0].mean().item(),
    "r_mpkpe": means[1].mean().item(),
    "joint_vel_error": means[2].mean().item(),
    "ee_pos_error": means[3].mean().item(),
    "ee_ori_error": means[4].mean().item(),
  }

  if cfg.output_file:
    output_path = Path(cfg.output_file).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2))

  env.close()
  return metrics


def main() -> None:
  args = tyro.cli(EvaluateConfig, prog=sys.argv[0])
  metrics = run_evaluate(args)
  print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
  main()
