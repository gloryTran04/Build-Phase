"""Official BDD100K JSON parser, Parquet prediction loader, and optical image stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.config import BDD100K_CLASSES
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction, SceneAttributes

VALID_CLASSES = set(BDD100K_CLASSES)
CATEGORY_ALIASES: dict[str, str] = {
    "person": "pedestrian",
    "motor": "motorcycle",
    "bike": "bicycle",
}


_LFS_POINTER_PREFIX = b"version https://git-lfs"


def is_downloaded(path: Path | str) -> bool:
    """True if the file exists with real content, not as a Git LFS pointer that was never pulled."""
    path = Path(path)
    if not path.is_file():
        return False
    if path.stat().st_size > 1024:
        return True
    with path.open("rb") as fh:
        return not fh.read(len(_LFS_POINTER_PREFIX)).startswith(_LFS_POINTER_PREFIX)


def is_image_file(path: Path) -> bool:
    """True for a real image on disk; False if missing or only an LFS pointer."""
    return is_downloaded(path)


def compute_image_optical_stats(image_path: Path | str) -> tuple[float, float, float]:
    """Compute (brightness, glare_ratio, blur_score) from an image using Pillow + NumPy."""
    with Image.open(image_path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.float32)

    brightness = float(np.mean(gray))
    glare_ratio = float(np.mean(gray > 245.0))
    # Fast discrete Laplacian variance approximation for sharpness
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    blur_score = float(np.var(lap))
    return brightness, glare_ratio, blur_score


def parse_bdd100k_json(
    json_path: Path | str,
    images_dir: Path | str | None = None,
    predictions_parquet: Path | str | None = None,
    max_frames: int | None = None,
) -> list[FrameRecord]:
    """Load BDD100K detection JSON labels and optional model predictions Parquet."""
    json_file = Path(json_path)
    raw_items: list[dict[str, Any]] = json.loads(json_file.read_text(encoding="utf-8"))
    if max_frames is not None:
        raw_items = raw_items[:max_frames]

    pred_by_image: dict[str, list[ModelPrediction]] = {}
    if predictions_parquet and Path(predictions_parquet).exists():
        pred_df = pd.read_parquet(predictions_parquet)
        for image_id, group in pred_df.groupby("image_id", sort=False):
            preds: list[ModelPrediction] = []
            for row in group.itertuples(index=False):
                probs_raw = getattr(row, "class_probs_json", "{}")
                probs = json.loads(probs_raw) if isinstance(probs_raw, str) else dict(probs_raw)
                if hasattr(row, "x1"):
                    b_coords = [float(row.x1), float(row.y1), float(row.x2), float(row.y2)]
                else:
                    b_coords = [float(v) for v in row.bbox]
                preds.append(
                    ModelPrediction(
                        pred_id=int(row.pred_id),
                        category=str(row.category),
                        bbox=b_coords,
                        confidence=float(row.confidence),
                        class_probs=probs,
                        source=str(getattr(row, "source", "full")),
                    )
                )
            pred_by_image[str(image_id)] = preds

    img_root = Path(images_dir) if images_dir else None
    frames: list[FrameRecord] = []

    for idx, item in enumerate(raw_items):
        image_id = str(item.get("name", f"frame_{idx:05d}.jpg"))
        attrs = item.get("attributes") or {}
        weather = str(attrs.get("weather", "clear") or "clear")
        scene = str(attrs.get("scene", "city street") or "city street")
        timeofday = str(attrs.get("timeofday", "daytime") or "daytime")

        img_path_str: str | None = None
        img_w = int(item.get("width", 1280))
        img_h = int(item.get("height", 720))
        brightness = float(attrs.get("brightness", 52.0 if timeofday == "night" else 135.0))
        glare_ratio = float(attrs.get("glare_ratio", 0.04 if timeofday == "night" else 0.01))
        blur_score = float(attrs.get("blur_score", 160.0))

        if item.get("image_rel_path"):
            rel_cand = Path(str(item["image_rel_path"]))
            if not rel_cand.is_absolute():
                rel_cand = json_file.resolve().parent.parent / rel_cand
            if is_image_file(rel_cand):
                img_path_str = str(rel_cand)

        if img_path_str is None and img_root is not None:
            candidate = img_root / image_id
            if is_image_file(candidate):
                img_path_str = str(candidate)
                if "width" not in item or "height" not in item:
                    with Image.open(candidate) as im:
                        img_w, img_h = im.size
                if "brightness" not in attrs:
                    brightness, glare_ratio, blur_score = compute_image_optical_stats(candidate)

        scene_attrs = SceneAttributes(
            weather=weather,
            scene=scene,
            timeofday=timeofday,
            brightness=brightness,
            glare_ratio=glare_ratio,
            blur_score=blur_score,
            annotator_id=str(attrs.get("annotator_id", "ann_01")),
            annotation_time_sec=float(attrs.get("annotation_time_sec", 24.0)),
        )

        annotations: list[BBoxAnnotation] = []
        raw_labels = item.get("labels") or []
        for ann_idx, lbl in enumerate(raw_labels):
            raw_cat = str(lbl.get("category", ""))
            cat = CATEGORY_ALIASES.get(raw_cat, raw_cat)
            box2d = lbl.get("box2d")
            if cat not in VALID_CLASSES or not box2d:
                continue
            lbl_attrs = lbl.get("attributes") or {}
            annotations.append(
                BBoxAnnotation(
                    ann_id=int(lbl.get("id", ann_idx + 1)),
                    category=cat,
                    bbox=[
                        float(box2d["x1"]),
                        float(box2d["y1"]),
                        float(box2d["x2"]),
                        float(box2d["y2"]),
                    ],
                    occluded=bool(lbl_attrs.get("occluded", False)),
                    truncated=bool(lbl_attrs.get("truncated", False)),
                )
            )

        frames.append(
            FrameRecord(
                image_id=image_id,
                cvat_frame=int(item.get("cvat_frame", idx)),
                width=img_w,
                height=img_h,
                image_path=img_path_str,
                scene_attrs=scene_attrs,
                annotations=annotations,
                predictions=pred_by_image.get(image_id, []),
            )
        )

    return frames


def save_frames_to_bdd100k_json(frames: list[FrameRecord], output_path: Path | str) -> None:
    """Serialize FrameRecords into standard BDD100K-compatible JSON format."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload: list[dict[str, Any]] = []
    for frame in frames:
        sa = frame.scene_attrs
        labels_list = []
        for ann in frame.annotations:
            labels_list.append(
                {
                    "id": ann.ann_id,
                    "category": ann.category,
                    "attributes": {
                        "occluded": ann.occluded,
                        "truncated": ann.truncated,
                    },
                    "box2d": {
                        "x1": round(ann.bbox[0], 2),
                        "y1": round(ann.bbox[1], 2),
                        "x2": round(ann.bbox[2], 2),
                        "y2": round(ann.bbox[3], 2),
                    },
                }
            )
        payload.append(
            {
                "name": frame.image_id,
                "cvat_frame": frame.cvat_frame,
                "attributes": {
                    "weather": sa.weather,
                    "scene": sa.scene,
                    "timeofday": sa.timeofday,
                    "brightness": round(sa.brightness, 2),
                    "glare_ratio": round(sa.glare_ratio, 4),
                    "blur_score": round(sa.blur_score, 2),
                    "annotator_id": sa.annotator_id,
                    "annotation_time_sec": round(sa.annotation_time_sec, 2),
                },
                "labels": labels_list,
            }
        )
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_predictions_to_parquet(frames: list[FrameRecord], output_path: Path | str) -> None:
    """Save reference detector + SAHI predictions to compact Apache Parquet."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for frame in frames:
        for pred in frame.predictions:
            rows.append(
                {
                    "image_id": frame.image_id,
                    "pred_id": pred.pred_id,
                    "category": pred.category,
                    "x1": round(pred.bbox[0], 2),
                    "y1": round(pred.bbox[1], 2),
                    "x2": round(pred.bbox[2], 2),
                    "y2": round(pred.bbox[3], 2),
                    "confidence": round(pred.confidence, 4),
                    "source": pred.source,
                    "class_probs_json": json.dumps({k: round(v, 4) for k, v in pred.class_probs.items()}),
                }
            )
    df = pd.DataFrame(rows)
    df.to_parquet(out_file, index=False)
