from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal

import tyro
from mjlab.scripts.play import PlayConfig as MjlabPlayConfig
from mjlab.scripts.play import run_play

from parc_g1.motion_tracker.tasks import *  # noqa: F401,F403

DEFAULT_TASK_ID = "ParcG1-Tracking-Flat-Unitree-G1"


@dataclass(frozen=True)
class PlayConfig:
  task_id: str = DEFAULT_TASK_ID
  agent: Literal["zero", "random", "trained"] = "trained"
  dataset_file: str | None = None
  motion_file: str | None = None
  motion_id: int | None = None
  motion_name: str | None = None
  checkpoint_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False


def run_tracker_play(cfg: PlayConfig) -> None:
  motion_path = cfg.motion_file or cfg.dataset_file
  if motion_path is None:
    raise ValueError("One of --dataset-file or --motion-file is required.")

  play_cfg = MjlabPlayConfig(
    agent=cfg.agent,
    checkpoint_file=cfg.checkpoint_file,
    motion_file=motion_path,
    num_envs=cfg.num_envs,
    device=cfg.device,
    video=cfg.video,
    video_length=cfg.video_length,
    video_height=cfg.video_height,
    video_width=cfg.video_width,
    camera=cfg.camera,
    viewer=cfg.viewer,
    no_terminations=cfg.no_terminations,
  )
  run_play(cfg.task_id, play_cfg)


def main() -> None:
  args = tyro.cli(PlayConfig, prog=sys.argv[0])
  run_tracker_play(args)


if __name__ == "__main__":
  main()
