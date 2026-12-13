"""Dataset loading helpers: ground truth, parquet predictions and the parsed-frame snapshot cache.

The snapshot cache lets the browser (Pyodide) build skip JSON parsing; scripts/deploy/build_web_static.py
replaces ``parse_frames_with_snapshot`` while recording, so callers must look it up on this module.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT
from src.data.bdd100k_parser import parse_bdd100k_json
from src.schemas import (
    ErrorGroundTruth,
    FrameRecord,
    ModelPrediction,
)


def load_ground_truths(gt_path: Path) -> list[ErrorGroundTruth]:
    raw_list: list[dict[str, Any]] = json.loads(gt_path.read_text(encoding="utf-8"))
    return [
        ErrorGroundTruth(
            image_id=str(item["image_id"]),
            has_error=bool(item["has_error"]),
            has_safety_critical_error=bool(item.get("has_safety_critical_error", False)),
            injected_errors=list(item.get("injected_errors", [])),
        )
        for item in raw_list
    ]


def predictions_from_parquet_group(grp: pd.DataFrame) -> list[ModelPrediction]:
    """Build ModelPrediction objects from one image's parquet rows (bbox list or x1..y2 columns)."""
    plist: list[ModelPrediction] = []
    for r in grp.itertuples(index=False):
        raw_probs = getattr(r, "class_probs_json", None)
        probs = json.loads(raw_probs) if isinstance(raw_probs, str) else dict(raw_probs or {})
        bbox = [float(r.x1), float(r.y1), float(r.x2), float(r.y2)] if hasattr(r, "x1") else [float(v) for v in r.bbox]
        plist.append(
            ModelPrediction(
                pred_id=int(r.pred_id),
                category=str(r.category),
                bbox=bbox,
                confidence=float(r.confidence),
                class_probs=probs,
                source=str(getattr(r, "source", "full")),
            )
        )
    return plist


FRAMES_SNAPSHOT_DIR = PROJECT_ROOT / "outputs" / "frames_snapshot"


def frames_snapshot_key(json_path: Path | str, images_dir: Path | str | None, parquet_path: Path | str | None) -> str:
    """Content hash of everything parse_bdd100k_json reads (labels, predictions, image folder presence)."""
    h = hashlib.sha256()
    h.update(Path(json_path).read_bytes())
    if parquet_path and Path(parquet_path).exists():
        h.update(Path(parquet_path).read_bytes())
    has_images = images_dir is not None and Path(images_dir).is_dir() and any(Path(images_dir).rglob("*.jpg"))
    h.update(b"images=1" if has_images else b"images=0")
    return h.hexdigest()[:24]


def parse_frames_with_snapshot(
    json_path: Path | str, images_dir: Path | str | None = None, parquet_path: Path | str | None = None
) -> list[FrameRecord]:
    """parse_bdd100k_json, served from a build-time pickle when one matches (browser build only ships them)."""
    if FRAMES_SNAPSHOT_DIR.is_dir():
        snap = FRAMES_SNAPSHOT_DIR / f"{frames_snapshot_key(json_path, images_dir, parquet_path)}.pkl"
        if snap.exists():
            with snap.open("rb") as fh:
                return pickle.load(fh)
    return parse_bdd100k_json(json_path, images_dir, parquet_path)
