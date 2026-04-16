from __future__ import annotations

import importlib
import pickle
from pathlib import Path

import numpy as np
import yaml


def _write_ms_file(path: Path) -> None:
  motion_data = {
    "root_pos": np.array(
      [
        [0.0, 0.0, 0.75],
        [0.1, 0.0, 0.75],
      ],
      dtype=np.float32,
    ),
    "root_rot": np.array(
      [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
      ],
      dtype=np.float32,
    ),
    "joint_rot": np.tile(
      np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
      (2, 29, 1),
    ),
    "body_contacts": np.zeros((2, 4), dtype=np.float32),
    "fps": 30,
    "loop_mode": "clamp",
  }
  terrain_data = {
    "hf": np.zeros((8, 8), dtype=np.float32),
    "hf_maxmin": np.zeros((8, 8, 2), dtype=np.float32),
    "min_point": np.array([-0.4, -0.4], dtype=np.float32),
    "dx": 0.1,
  }
  misc_data = {"motion_name": "synthetic_walk"}

  container = {
    "motion_data": pickle.dumps(motion_data),
    "terrain_data": pickle.dumps(terrain_data),
    "misc_data": pickle.dumps(misc_data),
  }
  with path.open("wb") as f:
    pickle.dump(container, f)


def test_dataset_adapter_reads_manifest_and_motion_file(tmp_path: Path):
  motion_file = tmp_path / "walk.pkl"
  _write_ms_file(motion_file)
  manifest = tmp_path / "motions.yaml"
  manifest.write_text(
    yaml.safe_dump(
      {
        "motions": [
          {"file": str(motion_file), "weight": 2.5, "name": "synthetic_walk"},
        ]
      }
    )
  )

  adapter_mod = importlib.import_module("parc_g1.motion_tracker.dataset_adapter")
  adapter = adapter_mod.PairedDatasetAdapter(manifest)
  entry = adapter.get_entry("synthetic_walk")

  assert len(adapter) == 1
  assert entry.name == "synthetic_walk"
  assert entry.weight == 2.5
  assert entry.motion_data.root_pos.shape == (2, 3)
  assert entry.terrain_data.hf.shape == (8, 8)
