"""Real street-photo loader & YOLOv8n + 2x2 Sliced SAHI runner for SpotlightQC (M13)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.bdd100k_parser import compute_image_optical_stats
from src.data.error_simulator import _box_area, _intersection_area, inject_realistic_human_errors
from src.schemas import (
    BBoxAnnotation,
    ErrorGroundTruth,
    FrameRecord,
    ModelPrediction,
    SceneAttributes,
)

COCO_TO_BDD100K: dict[int, str] = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic light",
    11: "traffic sign",
}

COCO_NAME_TO_BDD100K: dict[str, str] = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
    "stop sign": "traffic sign",
}


def _build_probs(cat: str, conf: float) -> dict[str, float]:
    probs = {cat: round(conf, 4)}
    rem = max(0.0, 1.0 - conf)
    twin_map = {
        "pedestrian": "rider",
        "car": "truck",
        "truck": "bus",
        "bus": "truck",
        "bicycle": "motorcycle",
        "motorcycle": "bicycle",
    }
    if cat in twin_map:
        probs[twin_map[cat]] = round(rem * 0.45, 4)
    return probs


def build_real_coco_dataset_and_predictions(
    coco_root: Path | str,
    target_images_dir: Path | str,
    yolo_weights: Path | str = "yolov8n.pt",
    error_frame_rate: float = 0.28,
    min_boxes_per_image: int = 2,
    strict_traffic_only: bool = True,
    seed: int = 42,
) -> tuple[list[FrameRecord], list[FrameRecord], list[ErrorGroundTruth]]:
    """Load real street/traffic photos + GT labels, run YOLOv8n (full + 2x2 SAHI), inject errors."""
    from ultralytics import YOLO

    c_root = Path(coco_root)
    img_src_dir = c_root / "images" / "train2017"
    lbl_src_dir = c_root / "labels" / "train2017"
    out_img_dir = Path(target_images_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    traffic_cats = {"car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign", "train"}
    model = YOLO(str(yolo_weights))
    clean_frames: list[FrameRecord] = []

    for img_path in sorted(img_src_dir.glob("*.jpg")):
        lbl_path = lbl_src_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        with Image.open(img_path) as im:
            w, h = im.size

        raw_boxes: list[tuple[str, list[float]]] = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id not in COCO_TO_BDD100K:
                continue
            cat = COCO_TO_BDD100K[cls_id]
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
            x1 = max(0.0, (xc - bw / 2.0) * w)
            y1 = max(0.0, (yc - bh / 2.0) * h)
            x2 = min(float(w), (xc + bw / 2.0) * w)
            y2 = min(float(h), (yc + bh / 2.0) * h)
            if (x2 - x1) >= 6.0 and (y2 - y1) >= 6.0:
                raw_boxes.append((cat, [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]))

        if len(raw_boxes) < min_boxes_per_image:
            continue
        if strict_traffic_only and not any(cat in traffic_cats for cat, _ in raw_boxes):
            continue

        # Sort by y2 ascending to infer physical occlusion from closer objects
        raw_boxes.sort(key=lambda p: p[1][3])
        annotations: list[BBoxAnnotation] = []
        for idx_b, (cat, box) in enumerate(raw_boxes, start=1):
            area_self = max(_box_area(box), 1.0)
            max_cov = 0.0
            for _, closer in raw_boxes[idx_b:]:
                if closer[3] >= box[3] + 3.0:
                    max_cov = max(max_cov, _intersection_area(box, closer) / area_self)
            is_occ = max_cov > 0.32
            is_trunc = box[0] <= 3.0 or box[1] <= 3.0 or box[2] >= w - 3.0 or box[3] >= h - 3.0
            annotations.append(
                BBoxAnnotation(
                    ann_id=idx_b,
                    category=cat,
                    bbox=box,
                    occluded=is_occ,
                    truncated=is_trunc,
                )
            )

        dst_img = out_img_dir / img_path.name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        brightness, glare_ratio, blur_score = compute_image_optical_stats(dst_img)
        tod = "night" if brightness < 65.0 else ("dawn/dusk" if brightness < 95.0 else "daytime")

        # Run REAL YOLOv8n full-frame pass + 2x2 overlapping SAHI slices
        predictions: list[ModelPrediction] = []
        pred_id = 1
        res_full = model.predict(str(dst_img), conf=0.15, verbose=False)[0]
        for box in res_full.boxes:
            raw_name = str(res_full.names[int(box.cls[0].item())])
            mapped = COCO_NAME_TO_BDD100K.get(raw_name)
            if mapped is None:
                continue
            conf = float(box.conf[0].item())
            bx = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            predictions.append(
                ModelPrediction(
                    pred_id=pred_id,
                    category=mapped,
                    bbox=bx,
                    confidence=conf,
                    class_probs=_build_probs(mapped, conf),
                    source="full",
                )
            )
            pred_id += 1

        # 2x2 overlapping slices to mimic SAHI on real photos
        with Image.open(dst_img) as im_rgb:
            im_rgb = im_rgb.convert("RGB")
            sw = int(w * 0.6)
            sh = int(h * 0.6)
            offsets = [(0, 0), (w - sw, 0), (0, h - sh), (w - sw, h - sh)]
            for ox, oy in offsets:
                crop = im_rgb.crop((ox, oy, ox + sw, oy + sh))
                res_s = model.predict(np.asarray(crop), conf=0.25, verbose=False)[0]
                for box in res_s.boxes:
                    raw_name = str(res_s.names[int(box.cls[0].item())])
                    mapped = COCO_NAME_TO_BDD100K.get(raw_name)
                    if mapped is None:
                        continue
                    bx1, by1, bx2, by2 = [float(v) for v in box.xyxy[0].tolist()]
                    if (bx2 - bx1) * (by2 - by1) <= 56.0 * 56.0:
                        conf = float(box.conf[0].item())
                        predictions.append(
                            ModelPrediction(
                                pred_id=pred_id,
                                category=mapped,
                                bbox=[round(bx1 + ox, 2), round(by1 + oy, 2), round(bx2 + ox, 2), round(by2 + oy, 2)],
                                confidence=conf,
                                class_probs=_build_probs(mapped, conf),
                                source="sahi",
                            )
                        )
                        pred_id += 1

        frame_idx = len(clean_frames)
        clean_frames.append(
            FrameRecord(
                image_id=img_path.name,
                cvat_frame=frame_idx,
                width=w,
                height=h,
                image_path=str(dst_img),
                scene_attrs=SceneAttributes(
                    weather="clear",
                    scene="city street",
                    timeofday=tod,
                    brightness=brightness,
                    glare_ratio=glare_ratio,
                    blur_score=blur_score,
                    annotator_id=f"ann_{(frame_idx % 5) + 1:02d}",
                    annotation_time_sec=24.0,
                ),
                annotations=annotations,
                predictions=predictions,
            )
        )

    noisy_frames, ground_truths = inject_realistic_human_errors(
        clean_frames, error_frame_rate=error_frame_rate, seed=seed
    )
    return clean_frames, noisy_frames, ground_truths
