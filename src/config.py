"""Configuration loader and domain constants for SpotlightQC (M13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

BDD100K_CLASSES: list[str] = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]

VULNERABLE_ROAD_USERS: set[str] = {"pedestrian", "rider", "motorcycle", "bicycle"}
VEHICLE_GROUP: set[str] = {"car", "truck", "bus", "train"}


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with target.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def team_predictions_parquet(data_dir: Path | str | None = None) -> Path:
    """Detector predictions for the team's 2,000 frames.

    Prefers the cross-fit file (every frame predicted by a model that never trained on it,
    from notebooks/M13_Colab_CrossFit_2K.ipynb) over the original in-sample ensemble.
    """
    data_dir = Path(data_dir) if data_dir else PROJECT_ROOT / "data"
    crossfit = data_dir / "vinh_crossfit_predictions.parquet"
    return crossfit if crossfit.exists() else data_dir / "vinh_da_ensemble_predictions.parquet"
