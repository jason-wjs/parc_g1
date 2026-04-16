from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DATA_DIR_KEY = "DATA_DIR"
DATA_PLACEHOLDER = "$DATA_DIR"
USER_CONFIG_ENV = "PARC_G1_USER_CONFIG"
USER_CONFIG_FILENAME = "data/configs/user_config.yaml"


def repo_root() -> Path:
  return Path(__file__).resolve().parents[3]


def resolve_user_config_path(user_config_path: str | Path | None = None) -> Path:
  if user_config_path is not None:
    path = Path(user_config_path).expanduser().resolve()
  elif os.environ.get(USER_CONFIG_ENV):
    path = Path(os.environ[USER_CONFIG_ENV]).expanduser().resolve()
  else:
    path = repo_root() / USER_CONFIG_FILENAME

  if not path.is_file():
    raise FileNotFoundError(f"Missing user config: {path}")
  return path


def load_data_dir(user_config_path: str | Path | None = None) -> Path:
  config_path = resolve_user_config_path(user_config_path)
  user_config = yaml.safe_load(config_path.read_text()) or {}
  if DATA_DIR_KEY not in user_config:
    raise KeyError(f"{DATA_DIR_KEY} not set in {config_path}")

  data_dir = Path(os.path.expandvars(str(user_config[DATA_DIR_KEY]))).expanduser()
  if not data_dir.is_absolute():
    raise ValueError(f"{DATA_DIR_KEY} must be an absolute path: {data_dir}")
  return data_dir


def apply_data_dir(value: Any, data_dir: Path) -> Any:
  if isinstance(value, dict):
    return {k: apply_data_dir(v, data_dir) for k, v in value.items()}
  if isinstance(value, list):
    return [apply_data_dir(v, data_dir) for v in value]
  if isinstance(value, tuple):
    return tuple(apply_data_dir(v, data_dir) for v in value)
  if isinstance(value, Path):
    return Path(str(value).replace(DATA_PLACEHOLDER, str(data_dir)))
  if isinstance(value, str):
    return value.replace(DATA_PLACEHOLDER, str(data_dir))
  return value


def resolve_path(
  path_value: str | Path,
  *,
  user_config_path: str | Path | None = None,
) -> Path:
  data_dir = load_data_dir(user_config_path=user_config_path)
  resolved_value = apply_data_dir(path_value, data_dir)
  return Path(os.path.expandvars(str(resolved_value))).expanduser()


def load_config(
  config_path: str | Path,
  *,
  user_config_path: str | Path | None = None,
) -> dict[str, Any]:
  config_path = Path(config_path).expanduser().resolve()
  if not config_path.is_file():
    raise FileNotFoundError(f"Config file does not exist: {config_path}")
  data_dir = load_data_dir(user_config_path=user_config_path)
  config = yaml.safe_load(config_path.read_text()) or {}
  return apply_data_dir(config, data_dir)

