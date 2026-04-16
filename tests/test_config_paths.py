from __future__ import annotations

import importlib
from pathlib import Path

import yaml


def test_load_config_expands_data_dir_placeholder(tmp_path: Path):
  data_dir = tmp_path / "dataset_root"
  data_dir.mkdir()
  user_config = tmp_path / "user_config.yaml"
  config_file = tmp_path / "tracker.yaml"

  user_config.write_text(yaml.safe_dump({"DATA_DIR": str(data_dir)}))
  config_file.write_text(
    yaml.safe_dump(
      {
        "dataset": "$DATA_DIR/motions.yaml",
        "nested": {"terrain_dir": "$DATA_DIR/terrains"},
      }
    )
  )

  path_mod = importlib.import_module("parc_g1.utils.path")
  config = path_mod.load_config(config_file, user_config_path=user_config)

  assert config["dataset"] == str(data_dir / "motions.yaml")
  assert config["nested"]["terrain_dir"] == str(data_dir / "terrains")
