"""JSON serialisation of a frame with its boxes, predictions, suspects and fix suggestions."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from src.signals.cccl_confident_learning import consolidate_predictions
from src.signals.domain_adaptation import assign_frame_domain
from src.workspace import DatasetBundle
from src.workspace.smart_fix import suggest_fix


def serialize_frame_detail(bundle: DatasetBundle, image_id: str) -> dict[str, Any]:
    if image_id not in bundle.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    frame = bundle.frame_by_id[image_id]
    q_item = bundle.queue_by_id[image_id]
    sa = frame.scene_attrs
    dom = assign_frame_domain(sa)

    c_preds = consolidate_predictions(frame.predictions) if frame.predictions else []
    pred_out = [
        {
            "pred_id": p_idx,
            "category": p.category,
            "bbox": [round(float(v), 2) for v in p.bbox[:4]],
            "confidence": round(float(p.confidence), 3),
            "votes": int(round(float(p.votes))),
            "source": "sahi+full" if p.dual_scale else "full",
        }
        for p_idx, p in enumerate(c_preds, start=1)
        if p.confidence >= 0.32
    ]

    reasons_out = []
    for idx, r in enumerate(q_item.reasons):
        reasons_out.append(
            {
                "index": idx,
                "issue_type": r.issue_type,
                "severity": r.severity,
                "risk_contribution": round(float(r.risk_contribution), 2),
                "bbox_hint": [round(float(v), 2) for v in r.bbox_hint[:4]] if r.bbox_hint else None,
                "annotation_id": r.annotation_id,
                "target_class": r.target_class,
                "pattern_key": r.pattern_key,
                "message_vi": r.message_vi,
                "message_en": r.message_en,
                "smart_fix": suggest_fix(frame, r),
            }
        )

    gt_obj = bundle.gt_by_id.get(image_id)
    return {
        "dataset_id": bundle.dataset_id,
        "image_id": frame.image_id,
        "cvat_frame": frame.cvat_frame,
        "width": frame.width,
        "height": frame.height,
        "image_url": f"/api/images/{frame.image_id}?dataset_id={bundle.dataset_id}",
        "cvat_url": q_item.cvat_url,
        "rank": q_item.rank,
        "total_frames": len(bundle.queue),
        "risk_score": round(float(q_item.risk_score), 2),
        "priority_tier": q_item.priority_tier,
        "domain": dom,
        "is_edited": image_id in bundle.edited_frames,
        "is_verified": image_id in bundle.verified_frames,
        "reviewer_verdict": bundle.decisions.get(image_id),
        "has_ground_truth_error": gt_obj.has_error if gt_obj else None,
        "scene_attrs": {
            "weather": sa.weather,
            "scene": sa.scene,
            "timeofday": sa.timeofday,
            "brightness": round(float(sa.brightness), 1),
            "glare_ratio": round(float(sa.glare_ratio), 4),
            "blur_score": round(float(sa.blur_score), 1),
            "annotator_id": sa.annotator_id,
            "annotation_time_sec": round(float(sa.annotation_time_sec), 1),
        },
        "annotations": [
            {
                "ann_id": a.ann_id,
                "category": a.category,
                "bbox": [round(float(v), 2) for v in a.bbox[:4]],
                "occluded": bool(a.occluded),
                "truncated": bool(a.truncated),
            }
            for a in frame.annotations
        ],
        "consensus_predictions": pred_out,
        "reasons": reasons_out,
    }
