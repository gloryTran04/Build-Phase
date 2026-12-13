"""Real-world QA Signal: Pre-label vs Human Edit Diff (Zero-Model QA without beating Pre-label)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.schemas import FrameRecord, ModelPrediction, SuspectRegion
from src.signals.geometry_rules import compute_iou


def evaluate_prelabel_human_diff(
    prelabel_boxes: list[ModelPrediction],
    human_frame: FrameRecord,
    high_conf_delete_thresh: float = 0.78,
) -> tuple[dict[str, float], list[SuspectRegion]]:
    """Compare original Pre-label snapshot against Annotator submission.

    Catches errors that NO detector model can catch by itself:
      1. ACCIDENTAL_DELETION: Annotator deleted a high-confidence pre-label box.
      2. RUBBER_STAMP_SUBMISSION: Complex frame (>=8 boxes) submitted in seconds with ~0 edits.
      3. SUSPECT_MASS_RECLASS: Human changed class of a confident pre-label box into an incompatible class.
    """
    anns = human_frame.annotations
    reasons: list[SuspectRegion] = []

    n_pre = len(prelabel_boxes)
    n_hum = len(anns)
    matched_pre: set[int] = set()
    matched_hum: set[int] = set()
    exact_unchanged_count = 0
    reclass_count = 0
    deleted_high_conf_count = 0

    if n_pre > 0 and n_hum > 0:
        iou_mat = np.zeros((n_pre, n_hum), dtype=np.float64)
        for i, pb in enumerate(prelabel_boxes):
            for j, hb in enumerate(anns):
                iou_mat[i, j] = compute_iou(pb.bbox, hb.bbox)
        r_idx, c_idx = linear_sum_assignment(1.0 - iou_mat)
        for i, j in zip(r_idx, c_idx):
            iou = float(iou_mat[i, j])
            if iou >= 0.40:
                matched_pre.add(int(i))
                matched_hum.add(int(j))
                pb = prelabel_boxes[i]
                hb = anns[j]
                if iou >= 0.96 and pb.category == hb.category:
                    exact_unchanged_count += 1
                elif pb.category != hb.category and pb.confidence >= 0.75:
                    reclass_count += 1
                    reasons.append(
                        SuspectRegion(
                            issue_type="SUSPECT_RECLASSIFY",
                            severity="HIGH",
                            risk_contribution=28.0,
                            bbox_hint=hb.bbox,
                            annotation_id=hb.ann_id,
                            target_class=pb.category,
                            pattern_key=f"DIFF_RECLASS:{pb.category}->{hb.category}",
                            message_vi=(
                                f"[DIFF] Box #{hb.ann_id} bị sửa từ Pre-label '{pb.category}' (conf={pb.confidence:.0%}) "
                                f"sang '{hb.category}' — cần kiểm tra có sửa nhầm không"
                            ),
                            message_en=(
                                f"[DIFF] Box #{hb.ann_id} was changed from pre-label '{pb.category}' (conf={pb.confidence:.0%}) "
                                f"to '{hb.category}' — check whether this edit is a mistake"
                            ),
                        )
                    )

    # 1. Check Accidental Deletion of high-confidence Pre-label boxes
    for i, pb in enumerate(prelabel_boxes):
        if i in matched_pre:
            continue
        if pb.confidence >= high_conf_delete_thresh:
            deleted_high_conf_count += 1
            cx = int(0.5 * (pb.bbox[0] + pb.bbox[2]))
            cy = int(0.5 * (pb.bbox[1] + pb.bbox[3]))
            reasons.append(
                SuspectRegion(
                    issue_type="ACCIDENTAL_DELETION",
                    severity="CRITICAL",
                    risk_contribution=38.0,
                    bbox_hint=pb.bbox,
                    annotation_id=None,
                    target_class=pb.category,
                    pattern_key=f"DIFF_DELETE:{pb.category}",
                    message_vi=(
                        f"[DIFF] Annotator đã XÓA MẤT box Pre-label '{pb.category}' "
                        f"(tâm x={cx}, y={cy}; Pre-label tự tin {pb.confidence:.0%}) — nghi lỡ tay bấm Delete!"
                    ),
                    message_en=(
                        f"[DIFF] Annotator DELETED the pre-label box '{pb.category}' "
                        f"(center x={cx}, y={cy}; pre-label confidence {pb.confidence:.0%}) — likely an accidental Delete"
                    ),
                )
            )

    # 2. Check Rubber-Stamping (zero edits on complex scene + very fast submit)
    unchanged_ratio = exact_unchanged_count / max(1, n_pre)
    is_rubber_stamp = (
        n_pre >= 8
        and unchanged_ratio >= 0.95
        and n_hum == n_pre
        and human_frame.scene_attrs.annotation_time_sec <= max(6.0, 0.8 * n_pre)
    )
    if is_rubber_stamp:
        reasons.append(
            SuspectRegion(
                issue_type="RUBBER_STAMP_SUBMISSION",
                severity="HIGH",
                risk_contribution=32.0,
                bbox_hint=None,
                annotation_id=None,
                target_class="frame",
                pattern_key="DIFF_RUBBER_STAMP",
                message_vi=(
                    f"[DIFF] Nghi duyệt ẩu (Rubber-Stamp): Ảnh đông {n_pre} vật thể nhưng giữ nguyên "
                    f"{exact_unchanged_count}/{n_pre} box nháp và nộp chỉ sau {human_frame.scene_attrs.annotation_time_sec:.1f}s!"
                ),
                message_en=(
                    f"[DIFF] Possible rubber-stamp review: busy scene with {n_pre} objects, kept "
                    f"{exact_unchanged_count}/{n_pre} draft boxes unchanged and submitted after only "
                    f"{human_frame.scene_attrs.annotation_time_sec:.1f}s"
                ),
            )
        )

    summary_feats: dict[str, float] = {
        "diff_deleted_high_conf": float(deleted_high_conf_count),
        "diff_reclassified": float(reclass_count),
        "diff_unchanged_ratio": float(round(unchanged_ratio, 3)),
        "diff_rubber_stamp": 1.0 if is_rubber_stamp else 0.0,
    }
    return summary_feats, reasons
