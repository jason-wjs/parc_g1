from __future__ import annotations

import importlib

import pytest


def test_package_imports():
  try:
    module = importlib.import_module("parc_g1")
  except Exception as exc:  # pragma: no cover - red phase should hit this path first
    pytest.fail(f"failed to import parc_g1: {exc}")

  assert getattr(module, "__version__", None) == "0.1.0"


def test_task_module_registers_custom_task():
  try:
    importlib.import_module("parc_g1.motion_tracker.tasks")
    registry = importlib.import_module("mjlab.tasks.registry")
  except Exception as exc:  # pragma: no cover - red phase should hit this path first
    pytest.fail(f"failed to import task registry: {exc}")

  tasks = registry.list_tasks()
  assert "ParcG1-Tracking-Flat-Unitree-G1" in tasks
