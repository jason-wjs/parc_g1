from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Literal

import tyro
from mjlab.scripts.train import TrainConfig as MjlabTrainConfig
from mjlab.scripts.train import launch_training

from parc_g1.motion_tracker.tasks import *  # noqa: F401,F403

DEFAULT_TASK_ID = "ParcG1-Tracking-Flat-Unitree-G1"


@dataclass(frozen=True)
class TrainConfig:
  task_id: str = DEFAULT_TASK_ID
  dataset_file: str = ""
  motion_id: int | None = None
  motion_name: str | None = None
  num_envs: int | None = None
  max_iterations: int | None = None
  run_name: str | None = None
  seed: int | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])


def run_train(cfg: TrainConfig) -> None:
  if not cfg.dataset_file:
    raise ValueError("--dataset-file is required.")

  mj_cfg = MjlabTrainConfig.from_task(cfg.task_id)
  motion_cfg = mj_cfg.env.commands["motion"]
  motion_cfg.motion_file = cfg.dataset_file
  motion_cfg.motion_id = cfg.motion_id
  motion_cfg.motion_name = cfg.motion_name

  if cfg.num_envs is not None:
    mj_cfg.env.scene.num_envs = cfg.num_envs
  if cfg.max_iterations is not None:
    mj_cfg.agent.max_iterations = cfg.max_iterations
  if cfg.run_name is not None:
    mj_cfg.agent.run_name = cfg.run_name
  if cfg.seed is not None:
    mj_cfg.agent.seed = cfg.seed
    mj_cfg.env.seed = cfg.seed

  mj_cfg.video = cfg.video
  mj_cfg.video_length = cfg.video_length
  mj_cfg.video_interval = cfg.video_interval
  mj_cfg.enable_nan_guard = cfg.enable_nan_guard
  mj_cfg.gpu_ids = cfg.gpu_ids

  launch_training(task_id=cfg.task_id, args=mj_cfg)


def main() -> None:
  args = tyro.cli(TrainConfig, prog=sys.argv[0])
  run_train(args)


if __name__ == "__main__":
  main()
