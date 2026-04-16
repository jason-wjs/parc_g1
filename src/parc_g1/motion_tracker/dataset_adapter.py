from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parc_g1.motion.io import (
  MSFileData,
  MotionManifestEntry,
  load_motion_manifest,
  load_ms_file,
)
from parc_g1.motion.kinematics import ReferenceMotion, convert_motion_to_reference
from parc_g1.robot.g1 import G1Description, get_g1_description


@dataclass(frozen=True)
class PairedDatasetEntry:
  index: int
  file: Path
  weight: float
  name: str
  motion_data: Any
  terrain_data: Any
  misc_data: dict[str, Any] | None


@dataclass(frozen=True)
class PaddedMotionLibrary:
  names: tuple[str, ...]
  weights: np.ndarray
  num_frames: np.ndarray
  joint_pos: np.ndarray
  joint_vel: np.ndarray
  body_pos_w: np.ndarray
  body_quat_w: np.ndarray
  body_lin_vel_w: np.ndarray
  body_ang_vel_w: np.ndarray
  terrain_data: tuple[Any | None, ...]
  misc_data: tuple[dict[str, Any] | None, ...]


class PairedDatasetAdapter:
  def __init__(self, manifest_or_motion_file: str | Path):
    self.path = Path(manifest_or_motion_file).expanduser().resolve()
    self._entries = self._load_entries(self.path)
    self._cache: dict[int, PairedDatasetEntry] = {}
    self._reference_cache: dict[tuple[int, tuple[str, ...]], ReferenceMotion] = {}

  @staticmethod
  def _load_entries(path: Path) -> list[MotionManifestEntry]:
    if path.suffix in {".pkl", ".pickle"}:
      return [MotionManifestEntry(file=str(path), weight=1.0, name=path.stem)]
    return load_motion_manifest(path)

  def __len__(self) -> int:
    return len(self._entries)

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(entry.display_name for entry in self._entries)

  def _normalize_key(self, key: int | str) -> int:
    if isinstance(key, int):
      if key < 0 or key >= len(self._entries):
        raise IndexError(f"Motion index out of range: {key}")
      return key

    for idx, entry in enumerate(self._entries):
      if key in {entry.display_name, entry.file, Path(entry.file).stem}:
        return idx
    raise KeyError(f"Unknown motion key: {key}")

  def get_entry(self, key: int | str) -> PairedDatasetEntry:
    idx = self._normalize_key(key)
    if idx not in self._cache:
      manifest_entry = self._entries[idx]
      file_data: MSFileData = load_ms_file(manifest_entry.file)
      self._cache[idx] = PairedDatasetEntry(
        index=idx,
        file=Path(manifest_entry.file).expanduser().resolve(),
        weight=float(manifest_entry.weight),
        name=manifest_entry.display_name,
        motion_data=file_data.motion_data,
        terrain_data=file_data.terrain_data,
        misc_data=file_data.misc_data,
      )
    return self._cache[idx]

  def get_reference_motion(
    self,
    key: int | str,
    *,
    body_names: tuple[str, ...],
    description: G1Description | None = None,
  ) -> ReferenceMotion:
    idx = self._normalize_key(key)
    cache_key = (idx, body_names)
    if cache_key not in self._reference_cache:
      entry = self.get_entry(idx)
      if entry.motion_data is None:
        raise ValueError(f"Motion file has no motion_data: {entry.file}")
      self._reference_cache[cache_key] = convert_motion_to_reference(
        entry.motion_data,
        body_names=body_names,
        description=description or get_g1_description(),
      )
    return self._reference_cache[cache_key]

  def build_motion_library(
    self,
    *,
    body_names: tuple[str, ...],
    description: G1Description | None = None,
  ) -> PaddedMotionLibrary:
    desc = description or get_g1_description()
    refs = [
      self.get_reference_motion(idx, body_names=body_names, description=desc)
      for idx in range(len(self))
    ]
    entries = [self.get_entry(idx) for idx in range(len(self))]

    max_frames = max(ref.joint_pos.shape[0] for ref in refs)
    num_motions = len(refs)
    num_bodies = len(body_names)
    num_joints = desc.num_actuated_joints

    joint_pos = np.zeros((num_motions, max_frames, num_joints), dtype=np.float32)
    joint_vel = np.zeros_like(joint_pos)
    body_pos_w = np.zeros((num_motions, max_frames, num_bodies, 3), dtype=np.float32)
    body_quat_w = np.zeros((num_motions, max_frames, num_bodies, 4), dtype=np.float32)
    body_lin_vel_w = np.zeros_like(body_pos_w)
    body_ang_vel_w = np.zeros_like(body_pos_w)
    num_frames = np.zeros(num_motions, dtype=np.int64)
    weights = np.zeros(num_motions, dtype=np.float32)

    for idx, (entry, ref) in enumerate(zip(entries, refs, strict=True)):
      frames = ref.joint_pos.shape[0]
      num_frames[idx] = frames
      weights[idx] = entry.weight
      joint_pos[idx, :frames] = ref.joint_pos
      joint_vel[idx, :frames] = ref.joint_vel
      body_pos_w[idx, :frames] = ref.body_pos_w
      body_quat_w[idx, :frames] = ref.body_quat_w
      body_lin_vel_w[idx, :frames] = ref.body_lin_vel_w
      body_ang_vel_w[idx, :frames] = ref.body_ang_vel_w

      if frames > 0:
        joint_pos[idx, frames:] = ref.joint_pos[-1]
        joint_vel[idx, frames:] = ref.joint_vel[-1]
        body_pos_w[idx, frames:] = ref.body_pos_w[-1]
        body_quat_w[idx, frames:] = ref.body_quat_w[-1]
        body_lin_vel_w[idx, frames:] = ref.body_lin_vel_w[-1]
        body_ang_vel_w[idx, frames:] = ref.body_ang_vel_w[-1]

    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
      weights.fill(1.0 / max(len(weights), 1))
    else:
      weights /= weight_sum

    return PaddedMotionLibrary(
      names=tuple(entry.name for entry in entries),
      weights=weights,
      num_frames=num_frames,
      joint_pos=joint_pos,
      joint_vel=joint_vel,
      body_pos_w=body_pos_w,
      body_quat_w=body_quat_w,
      body_lin_vel_w=body_lin_vel_w,
      body_ang_vel_w=body_ang_vel_w,
      terrain_data=tuple(entry.terrain_data for entry in entries),
      misc_data=tuple(entry.misc_data for entry in entries),
    )
