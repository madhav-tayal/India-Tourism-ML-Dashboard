"""Tiny config helper.

Every other module reads its paths from config/config.yaml through here, so
the scripts keep working no matter which folder you run them from.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config" / "config.yaml"

_cached = None


def load_config(path=None, reload=False):
    """Read config.yaml once and hand the same dict to everyone."""
    global _cached

    if _cached is not None and path is None and not reload:
        return _cached

    config_path = Path(path) if path else CONFIG_FILE
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if path is None:
        _cached = cfg
    return cfg


def project_path(relative):
    """config.yaml stores paths relative to the project root - expand them."""
    return (ROOT / relative).resolve()
