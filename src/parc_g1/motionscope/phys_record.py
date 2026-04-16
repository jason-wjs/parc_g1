from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from parc_g1.motion.io import MSFileData, MSMotionData, save_ms_file
from parc_g1.motion.kinematics import joint_angles_to_quats_xyzw, wxyz_to_xyzw
from parc_g1.motion_tracker.dataset_adapter import PairedDatasetAdapter
from parc_g1.motion_tracker.tasks import *  # noqa: F401,F403
from parc_g1.robot.g1 import get_g1_description

DEFAULT_TASK_ID = "ParcG1-Tracking-Flat-Unitree-G1"


@dataclass(frozen=True)
class PhysRecordConfig:
  task_id: str = DEFAULT_TASK_ID
  dataset_file: str = ""
  checkpoint_file: str = ""
  output_dir: str = ""
  device: str | None = None
  max_motions: int | None = None


def _record_single_motion(
  *,
  task_id: str,
  dataset_file: str,
  motion_name: str,
  checkpoint_file: Path,
  output_dir: Path,
  device: str,
) -> dict[str, object]:
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.observations["actor"].enable_corruption = False

  motion_cfg = env_cfg.commands["motion"]
  motion_cfg.motion_file = dataset_file
  motion_cfg.motion_name = motion_name
  motion_cfg.motion_id = None
  motion_cfg.sampling_mode = "start"

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(checkpoint_file), map_location=device)
  policy = runner.get_inference_policy(device=device)

  robot = env.unwrapped.scene["robot"]
  desc = get_g1_description()
  adapter = PairedDatasetAdapter(dataset_file)
  source_entry = adapter.get_entry(motion_name)

  root_pos_frames: list[np.ndarray] = []
  root_rot_frames: list[np.ndarray] = []
  joint_pos_frames: list[np.ndarray] = []

  obs = env.get_observations()
  env.unwrapped.command_manager.compute(dt=env.unwrapped.step_dt)

  done = False
  success = False
  while not done:
    root_pos_frames.append(robot.data.body_link_pos_w[0, 0].detach().cpu().numpy().copy())
    root_rot_frames.append(robot.data.body_link_quat_w[0, 0].detach().cpu().numpy().copy())
    joint_pos_frames.append(robot.data.joint_pos[0].detach().cpu().numpy().copy())

    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, _ = env.step(actions)

    done = bool(dones[0].item())
    if done:
      terminated = bool(env.unwrapped.termination_manager.terminated[0].item())
      truncated = bool(env.unwrapped.termination_manager.time_outs[0].item())
      success = truncated and not terminated

  env.close()

  if not success:
    return {"motion_name": motion_name, "success": False}

  root_pos = np.stack(root_pos_frames, axis=0).astype(np.float32)
  root_rot_xyzw = wxyz_to_xyzw(np.stack(root_rot_frames, axis=0)).astype(np.float32)
  joint_pos = np.stack(joint_pos_frames, axis=0).astype(np.float64)
  joint_rot_xyzw = joint_angles_to_quats_xyzw(joint_pos, desc.joint_axes).astype(np.float32)
  body_contacts = None
  if source_entry.motion_data is not None:
    body_contacts = source_entry.motion_data.body_contacts

  output_motion = MSMotionData(
    root_pos=root_pos,
    root_rot=root_rot_xyzw,
    joint_rot=joint_rot_xyzw,
    body_contacts=body_contacts,
    fps=int(source_entry.motion_data.fps),
    loop_mode=str(source_entry.motion_data.loop_mode),
  )
  output_misc = dict(source_entry.misc_data or {})
  output_misc["phys_record_source_motion"] = motion_name
  output_misc["phys_record_checkpoint"] = str(checkpoint_file)

  output_file = output_dir / f"{motion_name}.pkl"
  save_ms_file(
    MSFileData(
      motion_data=output_motion,
      terrain_data=source_entry.terrain_data,
      misc_data=output_misc,
    ),
    output_file,
  )
  return {"motion_name": motion_name, "success": True, "file": str(output_file)}


def run_phys_record(cfg: PhysRecordConfig) -> list[dict[str, object]]:
  if not cfg.dataset_file:
    raise ValueError("--dataset-file is required.")
  if not cfg.checkpoint_file:
    raise ValueError("--checkpoint-file is required.")
  if not cfg.output_dir:
    raise ValueError("--output-dir is required.")

  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  output_dir = Path(cfg.output_dir).expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)
  checkpoint_file = Path(cfg.checkpoint_file).expanduser().resolve()

  adapter = PairedDatasetAdapter(cfg.dataset_file)
  motion_names = list(adapter.names)
  if cfg.max_motions is not None:
    motion_names = motion_names[: cfg.max_motions]

  results = [
    _record_single_motion(
      task_id=cfg.task_id,
      dataset_file=cfg.dataset_file,
      motion_name=motion_name,
      checkpoint_file=checkpoint_file,
      output_dir=output_dir,
      device=device,
    )
    for motion_name in motion_names
  ]

  successful = [
    {"file": result["file"], "weight": 1.0, "name": result["motion_name"]}
    for result in results
    if result.get("success")
  ]
  (output_dir / "motions.yaml").write_text(
    yaml.safe_dump({"motions": successful}, sort_keys=False)
  )
  return results


def main() -> None:
  args = tyro.cli(PhysRecordConfig, prog=sys.argv[0])
  results = run_phys_record(args)
  print(json.dumps(results, indent=2))


if __name__ == "__main__":
  main()
