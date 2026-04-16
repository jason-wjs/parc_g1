from __future__ import annotations

import importlib


def test_g1_asset_wrapper_exposes_official_asset_paths():
  robot_mod = importlib.import_module("parc_g1.robot.g1")
  desc = robot_mod.get_g1_description()

  assert desc.xml_path.exists()
  assert desc.num_actuated_joints == 29
  assert "torso_link" in desc.body_names
