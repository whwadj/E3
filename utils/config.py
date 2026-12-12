"""Configuration helpers with paths anchored at the project root."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.json"


def project_path(value):
    """Resolve a configured path relative to the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path=DEFAULT_CONFIG):
    """Load a UTF-8 JSON experiment configuration."""
    config_path = project_path(path)
    with config_path.open(encoding="utf-8") as stream:
        return json.load(stream)
