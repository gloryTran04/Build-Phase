"""Standalone real-photo demo of Pre-label vs Human Edit Diff (Case Study)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.bdd100k_parser import parse_bdd100k_json
from src.schemas import ModelPrediction
from src.signals.geometry_rules import evaluate_geometry_and_attribute_rules
from src.signals.prelabel_diff import evaluate_prelabel_human_diff


def run_case_study() -> None:
    config = load_config()
    clean_json = ROOT / "data" / "annotations_clean.json"
    img_dir = ROOT / "data" / "images_subset_2k"
    frames = parse_bdd100k_json(clean_json, images_dir=img_dir)

    # Pick the most crowded real street photo (e.g., 000000000257.jpg or 000000000540.jpg)
    target = max(frames, key=lambda f: len(f.annotations))

    # Build simulated "world-class Pre-label" snapshot from clean boxes
    prelabel_boxes: list[ModelPrediction] = [
        ModelPrediction(
            pred_id=a.ann_id,
            category=a.category,
            bbox=list(a.bbox),
            confidence=0.92 if i % 2 == 0 else 0.86,
            source="full",
        )
        for i, a in enumerate(target.annotations)
    ]

    # Case A: Annotator accidentally deletes a confident pedestrian/car + forgets occluded
    case_a = copy.deepcopy(target)
    case_a.scene_attrs.annotation_time_sec = 22.0
    victim_del = next((a for a in case_a.annotations if a.category in {"pedestrian", "car"}), case_a.annotations[0])
    case_a.annotations = [a for a in case_a.annotations if a.ann_id != victim_del.ann_id]
    for a in case_a.annotations:
        if a.occluded:
            a.occluded = False
            break

    # Case B: Rubber-stamping (0 edits on crowded frame, submitted in 3.5s)
    case_b = copy.deepcopy(target)
    case_b.scene_attrs.annotation_time_sec = 3.5

    print(f"\n=== CHAY MAU CASE THUC TE TREN ANH THAT: {target.image_id} ({target.width}x{target.height}, {len(target.annotations)} vat the) ===")

    for label, sub in [
        ("CA 1: Annotator lo tay XOA NHAM 1 box Pre-label + tat co occluded", case_a),
        ("CA 2: Annotator LUOI (Rubber-Stamp: 0 sua chua, bam Submit trong 3.5s)", case_b),
    ]:
        diff_feats, diff_reasons = evaluate_prelabel_human_diff(prelabel_boxes, sub)
        _, geom_reasons = evaluate_geometry_and_attribute_rules(sub, config)
        all_reasons = diff_reasons + geom_reasons
        print(f"\n--- {label} ---")
        print(f"So tin hieu bat duoc: {len(all_reasons)} | Chi so Diff: {diff_feats}")
        for idx, r in enumerate(all_reasons[:5], start=1):
            print(f"  {idx}. [{r.issue_type} | {r.severity}] {r.message_vi}")


if __name__ == "__main__":
    run_case_study()
