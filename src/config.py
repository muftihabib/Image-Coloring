"""Central configuration, loaded from params.yaml."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())


def path(key: str) -> Path:
    return ROOT / PARAMS["model"][key]
