"""Suggested fixes for flagged regions, shown next to each reason in the review UI."""

from __future__ import annotations

from typing import Any

from src.geometry import compute_iou
from src.schemas import FrameRecord, SuspectRegion
from src.signals.cccl_confident_learning import consolidate_predictions


def suggest_fix(frame: FrameRecord, reason: SuspectRegion) -> dict[str, Any]:
    """Describe the suggested fix for a flagged region: the action and, where relevant, the target box."""
    itype = reason.issue_type
    if itype in {"CLASS_CONFUSION", "SUSPECT_RECLASSIFY"} and reason.annotation_id is not None:
        return {
            "action": "relabel",
            "label": f"Relabel -> {reason.target_class}",
            "target_class": reason.target_class,
            "annotation_id": reason.annotation_id,
            "suggested_bbox": reason.bbox_hint,
        }
    if itype in {"MISSING_OBJECT", "ACCIDENTAL_DELETION"} and reason.bbox_hint is not None:
        verb = "Restore" if itype == "ACCIDENTAL_DELETION" else "Add Missing"
        return {
            "action": "add_box",
            "label": f"+ {verb} '{reason.target_class}'",
            "target_class": reason.target_class,
            "annotation_id": None,
            "suggested_bbox": [round(float(v), 2) for v in reason.bbox_hint[:4]],
        }
    if itype in {"GHOST_BOX", "DUPLICATE_BOX", "TINY_OR_INVALID_BOX"} and reason.annotation_id is not None:
        return {
            "action": "delete_box",
            "label": f"Delete Box #{reason.annotation_id}",
            "target_class": reason.target_class,
            "annotation_id": reason.annotation_id,
            "suggested_bbox": None,
        }
    if itype == "OCCLUSION_CONFLICT" and reason.annotation_id is not None:
        return {
            "action": "set_occluded",
            "label": "Set occluded = true",
            "target_class": reason.target_class,
            "annotation_id": reason.annotation_id,
            "suggested_bbox": reason.bbox_hint,
        }
    if itype == "TRUNCATION_CONFLICT" and reason.annotation_id is not None:
        return {
            "action": "set_truncated",
            "label": "Set truncated = true",
            "target_class": reason.target_class,
            "annotation_id": reason.annotation_id,
            "suggested_bbox": reason.bbox_hint,
        }
    if itype in {"BOUNDARY_MISMATCH", "PERSPECTIVE_OUTLIER"} and reason.annotation_id is not None:
        ann = next((a for a in frame.annotations if a.ann_id == reason.annotation_id), None)
        snap_bbox = list(reason.bbox_hint) if reason.bbox_hint else None
        if ann is not None:
            best_p = None
            best_iou = 0.22
            c_preds = consolidate_predictions(frame.predictions) if frame.predictions else []
            for p in c_preds:
                iou = compute_iou(ann.bbox, p.bbox)
                bonus = 0.12 if p.category == ann.category else 0.0
                if iou + bonus > best_iou:
                    best_iou = iou + bonus
                    best_p = p
            if best_p is not None and compute_iou(ann.bbox, best_p.bbox) < 0.96:
                snap_bbox = [round(float(v), 2) for v in best_p.bbox[:4]]
            elif snap_bbox is not None:
                # Fallback geometric adjustment for extreme aspect-ratio outlier
                x1, y1, x2, y2 = ann.bbox
                w = max(8.0, x2 - x1)
                h = max(8.0, y2 - y1)
                if w / h > 2.8:
                    pad = 0.25 * w - 0.5 * h
                    y1 = max(0.0, y1 - max(6.0, pad))
                    y2 = min(float(frame.height), y2 + max(6.0, pad))
                snap_bbox = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
        return {
            "action": "snap_bbox",
            "label": f"Snap Box #{reason.annotation_id} Contour",
            "target_class": reason.target_class,
            "annotation_id": reason.annotation_id,
            "suggested_bbox": snap_bbox,
        }
    return {
        "action": "verify_frame",
        "label": "Mark Frame Verified",
        "target_class": reason.target_class,
        "annotation_id": None,
        "suggested_bbox": None,
    }
