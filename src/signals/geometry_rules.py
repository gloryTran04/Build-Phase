"""Signal Stream 2: Zero-AI Geometric, Perspective & Attribute Consistency Rules."""

from __future__ import annotations

from typing import Any

from src.config import VEHICLE_GROUP
from src.schemas import BBoxAnnotation, FrameRecord, SuspectRegion


def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    inter = intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = box_area(box_a) + box_area(box_b) - inter
    return inter / max(union, 1e-6)


# Generous physical perspective bounds on 1280x720 ADAS front camera
# Maps category -> (min_y2, min_aspect_w_over_h, max_aspect_w_over_h)
PERSPECTIVE_BOUNDS: dict[str, tuple[float, float, float]] = {
    "car": (315.0, 0.72, 2.65),
    "truck": (305.0, 0.65, 2.95),
    "bus": (305.0, 0.65, 3.10),
    "train": (290.0, 0.60, 4.00),
    "pedestrian": (320.0, 0.20, 0.88),
    "rider": (320.0, 0.22, 0.95),
    "motorcycle": (325.0, 0.42, 1.65),
    "bicycle": (325.0, 0.42, 1.65),
}


def evaluate_geometry_and_attribute_rules(
    frame: FrameRecord,
    config: dict[str, Any],
) -> tuple[dict[str, float], list[SuspectRegion]]:
    """Check geometric, perspective, duplicate, occlusion, and truncation consistency."""
    sig_cfg = config["signals"]
    occ_thresh = float(sig_cfg.get("occlusion_overlap_ratio", 0.32))
    dup_thresh = float(sig_cfg.get("duplicate_iou_threshold", 0.72))
    edge_margin = float(sig_cfg.get("edge_truncation_margin_px", 4.0))

    anns = frame.annotations
    reasons: list[SuspectRegion] = []

    n_occ_conflict = 0
    n_trunc_conflict = 0
    n_duplicate = 0
    n_perspective_outlier = 0
    max_occ_ratio_unflagged = 0.0
    max_dup_iou = 0.0

    # 1. Pairwise checks: Occlusion contradiction & Duplicate boxes
    for i, ann_a in enumerate(anns):
        area_a = max(box_area(ann_a.bbox), 1.0)

        # Check truncation against image borders
        touches_border = (
            ann_a.bbox[0] <= edge_margin
            or ann_a.bbox[1] <= edge_margin
            or ann_a.bbox[2] >= frame.width - edge_margin
            or ann_a.bbox[3] >= frame.height - edge_margin
        )
        if touches_border and not ann_a.truncated and area_a > 250.0:
            n_trunc_conflict += 1
            reasons.append(
                SuspectRegion(
                    issue_type="TRUNCATION_CONFLICT",
                    severity="MEDIUM",
                    risk_contribution=14.0,
                    bbox_hint=ann_a.bbox,
                    annotation_id=ann_a.ann_id,
                    target_class=ann_a.category,
                    pattern_key=f"TRUNCATION_CONFLICT:{ann_a.category}",
                    message_vi=(
                        f"Box #{ann_a.ann_id} ('{ann_a.category}') chạm sát mép khung hình "
                        f"nhưng đang để cờ truncated = False"
                    ),
                )
            )

        # Check physical perspective / horizon plausibility (scaled to actual frame height)
        if ann_a.category in PERSPECTIVE_BOUNDS:
            min_y2, min_ar, max_ar = PERSPECTIVE_BOUNDS[ann_a.category]
            scaled_min_y2 = min_y2 * (frame.height / 720.0)
            ar = ann_a.width / max(ann_a.height, 1.0)
            floating_high = ann_a.bbox[3] < scaled_min_y2 and ann_a.height > (36.0 * frame.height / 720.0)
            bad_aspect = (ar < min_ar or ar > max_ar) and not ann_a.truncated and not ann_a.occluded
            if floating_high or bad_aspect:
                n_perspective_outlier += 1
                detail = (
                    f"nằm lơ lửng phía trên đường chân trời (y2={ann_a.bbox[3]:.0f}px)"
                    if floating_high
                    else f"tỉ lệ rộng/cao bất thường ({ar:.2f})"
                )
                reasons.append(
                    SuspectRegion(
                        issue_type="PERSPECTIVE_OUTLIER",
                        severity="HIGH" if floating_high else "MEDIUM",
                        risk_contribution=22.0 if floating_high else 13.0,
                        bbox_hint=ann_a.bbox,
                        annotation_id=ann_a.ann_id,
                        target_class=ann_a.category,
                        pattern_key=f"PERSPECTIVE_OUTLIER:{ann_a.category}",
                        message_vi=(
                            f"Box #{ann_a.ann_id} ('{ann_a.category}') bất thường phối cảnh camera: {detail}"
                        ),
                    )
                )

        # Check occlusion against closer foreground objects
        best_fg_id: int | None = None
        best_cov = 0.0
        for j, ann_b in enumerate(anns):
            if i == j:
                continue
            iou = compute_iou(ann_a.bbox, ann_b.bbox)
            same_or_vehicle = (ann_a.category == ann_b.category) or (
                ann_a.category in VEHICLE_GROUP and ann_b.category in VEHICLE_GROUP
            )
            if j > i and iou >= dup_thresh and same_or_vehicle:
                n_duplicate += 1
                max_dup_iou = max(max_dup_iou, iou)
                reasons.append(
                    SuspectRegion(
                        issue_type="DUPLICATE_BOX",
                        severity="HIGH",
                        risk_contribution=24.0,
                        bbox_hint=ann_b.bbox,
                        annotation_id=ann_b.ann_id,
                        target_class=ann_b.category,
                        pattern_key=f"DUPLICATE_BOX:{ann_b.category}",
                        message_vi=(
                            f"Nghi vẽ đúp Box #{ann_b.ann_id} trùng với Box #{ann_a.ann_id} "
                            f"('{ann_b.category}', IoU = {iou:.2f})"
                        ),
                    )
                )

            # Foreground object has lower bottom edge (larger y2) in camera perspective
            if ann_b.bbox[3] >= ann_a.bbox[3] + 4.0 and iou < dup_thresh:
                cov = intersection_area(ann_a.bbox, ann_b.bbox) / area_a
                if cov > best_cov:
                    best_cov = cov
                    best_fg_id = ann_b.ann_id

        if not ann_a.occluded and best_cov >= occ_thresh and best_fg_id is not None:
            n_occ_conflict += 1
            max_occ_ratio_unflagged = max(max_occ_ratio_unflagged, best_cov)
            reasons.append(
                SuspectRegion(
                    issue_type="OCCLUSION_CONFLICT",
                    severity="MEDIUM",
                    risk_contribution=18.0 + 12.0 * min(1.0, best_cov),
                    bbox_hint=ann_a.bbox,
                    annotation_id=ann_a.ann_id,
                    target_class=ann_a.category,
                    pattern_key=f"OCCLUSION_CONFLICT:{ann_a.category}",
                    message_vi=(
                        f"Box #{ann_a.ann_id} ('{ann_a.category}') bị che khuất {best_cov * 100:.0f}% "
                        f"bởi Box #{best_fg_id} nhưng đang để cờ occluded = False"
                    ),
                )
            )

    features = {
        "geom_occ_conflict_count": float(n_occ_conflict),
        "geom_trunc_conflict_count": float(n_trunc_conflict),
        "geom_duplicate_count": float(n_duplicate),
        "geom_perspective_outlier_count": float(n_perspective_outlier),
        "geom_max_unflagged_occ_ratio": float(max_occ_ratio_unflagged),
        "geom_max_dup_iou": float(max_dup_iou),
        "geom_total_rule_violations": float(
            n_occ_conflict + n_trunc_conflict + n_duplicate + n_perspective_outlier
        ),
    }
    return features, reasons
