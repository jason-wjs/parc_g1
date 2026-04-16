from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

MOTION_DATA_KEY = "motion_data"
TERRAIN_DATA_KEY = "terrain_data"
MISC_DATA_KEY = "misc_data"


@dataclass
class MSMotionData:
  root_pos: np.ndarray
  root_rot: np.ndarray
  joint_rot: np.ndarray
  body_contacts: np.ndarray | None
  fps: int
  loop_mode: str


@dataclass
class MSTerrainData:
  hf: np.ndarray
  hf_maxmin: np.ndarray
  min_point: np.ndarray
  dx: float


@dataclass
class MSFileData:
  motion_data: MSMotionData | None
  terrain_data: MSTerrainData | None
  misc_data: dict[str, Any] | None


@dataclass(frozen=True)
class MotionManifestEntry:
  file: str
  weight: float = 1.0
  name: str | None = None

  @property
  def display_name(self) -> str:
    return self.name or Path(self.file).stem


def _unpickle_or_none(container: dict[str, Any], key: str) -> Any | None:
  payload = container.get(key)
  if payload is None:
    return None
  return pickle.loads(payload)


def load_ms_file(filepath: str | Path) -> MSFileData:
  path = Path(filepath).expanduser().resolve()
  with path.open("rb") as f:
    container = pickle.load(f)

  motion_data = _unpickle_or_none(container, MOTION_DATA_KEY)
  terrain_data = _unpickle_or_none(container, TERRAIN_DATA_KEY)
  misc_data = _unpickle_or_none(container, MISC_DATA_KEY)

  motion = MSMotionData(**motion_data) if motion_data is not None else None
  terrain = MSTerrainData(**terrain_data) if terrain_data is not None else None
  return MSFileData(motion_data=motion, terrain_data=terrain, misc_data=misc_data)


def save_ms_file(data: MSFileData, filepath: str | Path) -> None:
  path = Path(filepath).expanduser().resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  container = {
    MOTION_DATA_KEY: None if data.motion_data is None else pickle.dumps(vars(data.motion_data)),
    TERRAIN_DATA_KEY: None if data.terrain_data is None else pickle.dumps(vars(data.terrain_data)),
    MISC_DATA_KEY: None if data.misc_data is None else pickle.dumps(data.misc_data),
  }
  with path.open("wb") as f:
    pickle.dump(container, f)


def load_motion_manifest(manifest_path: str | Path) -> list[MotionManifestEntry]:
  path = Path(manifest_path).expanduser().resolve()
  config = yaml.safe_load(path.read_text()) or {}
  motions = config.get("motions", [])
  return [MotionManifestEntry(**motion) for motion in motions]

