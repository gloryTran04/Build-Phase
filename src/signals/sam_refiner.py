"""Optional 2-stage MobileSAM refiner for OCCLUSION_CONFLICT and TRUNCATION_CONFLICT.

Stage 1 picks candidate boxes with cheap 2D geometry; stage 2 runs MobileSAM only on
those frames and keeps a conflict when the object mask confirms it. Enabled through
``signals.sam_refiner.enabled`` in configs/config.yaml. Requires opencv, ultralytics and
torch (requirements-sam.txt) plus the MobileSAM weights; without them it returns early.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, VULNERABLE_ROAD_USERS
from src.schemas import BBoxAnnotation, FrameRecord, SuspectRegion
from src.signals.geometry_rules import (
    BatchGeometryStats,
    box_area,
    compute_iou,
    compute_mask_union_coverage,
    intersection_area,
)

_SAM_CACHE: dict[str, Any] = {}


def _resolve_weights_path(weights_path: str | Path) -> Path | None:
    p = Path(weights_path)
    candidates = [p] if p.is_absolute() else [PROJECT_ROOT / p, PROJECT_ROOT.parent / p.name]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return None


def _get_sam_model(weights_path: str | Path) -> Any:
    """Lazily load and cache Ultralytics SAM model; return None if unavailable."""
    resolved = _resolve_weights_path(weights_path)
    if resolved is None:
        return None
    key = str(resolved)
    if key in _SAM_CACHE:
        return _SAM_CACHE[key]
    try:
        from ultralytics import SAM

        model = SAM(key)
        _SAM_CACHE[key] = model
        return model
    except Exception:
        return None


def evaluate_sam_truncation_mask(
    mask: np.ndarray | None,
    bbox: list[float],
    fw: int,
    fh: int,
    ignore_top_edge: bool = True,
    max_mask_dist_px: float = 1.0,
    min_span_ratio: float = 0.45,
    min_border_px: float = 45.0,
    trunc_edges: list[str] | None = None,
) -> tuple[bool, dict[str, float]]:
    """Verify whether a box's SAM mask is genuinely flush-cut at the image border."""
    empty_metrics = {
        "mask_dist_to_edge_px": 999.0,
        "mask_border_span_ratio": 0.0,
        "mask_border_px_max": 0.0,
    }
    if mask is None or fw <= 1 or fh <= 1 or not np.any(mask):
        return False, empty_metrics

    active_edges = (
        set(trunc_edges)
        if trunc_edges is not None
        else ({"left", "right", "bottom"} if ignore_top_edge else {"left", "right", "bottom", "top"})
    )
    if not active_edges:
        return False, empty_metrics

    m = mask.astype(bool, copy=False)
    x1 = max(0, min(fw, int(round(bbox[0]))))
    y1 = max(0, min(fh, int(round(bbox[1]))))
    x2 = max(0, min(fw, int(round(bbox[2]))))
    y2 = max(0, min(fh, int(round(bbox[3]))))
    w_a = max(1.0, float(bbox[2] - bbox[0]))
    h_a = max(1.0, float(bbox[3] - bbox[1]))

    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return False, empty_metrics

    dists: list[int] = []
    if "left" in active_edges:
        dists.append(int(xs.min()))
    if "right" in active_edges:
        dists.append((fw - 1) - int(xs.max()))
    if "bottom" in active_edges:
        dists.append((fh - 1) - int(ys.max()))
    if "top" in active_edges:
        dists.append(int(ys.min()))
    mask_dist = float(min(dists))

    left_touch = float(m[y1:y2, 0 : min(2, fw)].any(axis=1).sum()) if ("left" in active_edges and y2 > y1) else 0.0
    right_touch = (
        float(m[y1:y2, max(0, fw - 2) : fw].any(axis=1).sum()) if ("right" in active_edges and y2 > y1) else 0.0
    )
    bot_touch = (
        float(m[max(0, fh - 2) : fh, x1:x2].any(axis=0).sum()) if ("bottom" in active_edges and x2 > x1) else 0.0
    )
    top_touch = float(m[0 : min(2, fh), x1:x2].any(axis=0).sum()) if ("top" in active_edges and x2 > x1) else 0.0

    span_ratio = max(left_touch / h_a, right_touch / h_a, bot_touch / w_a, top_touch / w_a)
    border_px_max = max(left_touch, right_touch, bot_touch, top_touch)

    triggered = mask_dist <= max_mask_dist_px and span_ratio >= min_span_ratio and border_px_max >= min_border_px
    return triggered, {
        "mask_dist_to_edge_px": mask_dist,
        "mask_border_span_ratio": span_ratio,
        "mask_border_px_max": border_px_max,
    }


def evaluate_sam_occlusion_masks(
    target_bbox: list[float],
    fg_masks: list[np.ndarray],
    min_fg_box_ratio: float = 0.35,
    min_fg_core_ratio: float = 0.28,
) -> tuple[bool, dict[str, float]]:
    """Verify real foreground mask intrusion inside target box & its 80% central core."""
    if not fg_masks:
        return False, {"fg_box_ratio": 0.0, "fg_core_ratio": 0.0}

    ref_h, ref_w = fg_masks[0].shape[:2]
    x1 = max(0, min(ref_w, int(round(target_bbox[0]))))
    y1 = max(0, min(ref_h, int(round(target_bbox[1]))))
    x2 = max(0, min(ref_w, int(round(target_bbox[2]))))
    y2 = max(0, min(ref_h, int(round(target_bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return False, {"fg_box_ratio": 0.0, "fg_core_ratio": 0.0}

    fg_union = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for fm in fg_masks:
        if fm is not None:
            fg_union |= fm[y1:y2, x1:x2].astype(bool, copy=False)

    crop_area = max(1.0, float((y2 - y1) * (x2 - x1)))
    fg_box_ratio = float(fg_union.sum()) / crop_area

    w_a = float(x2 - x1)
    h_a = float(y2 - y1)
    cx1 = max(0, int(round(0.10 * w_a)))
    cy1 = max(0, int(round(0.10 * h_a)))
    cx2 = min(x2 - x1, int(round(0.90 * w_a)))
    cy2 = min(y2 - y1, int(round(0.90 * h_a)))
    if cx2 > cx1 and cy2 > cy1:
        core_area = max(1.0, float((cx2 - cx1) * (cy2 - cy1)))
        fg_core_ratio = float(fg_union[cy1:cy2, cx1:cx2].sum()) / core_area
    else:
        fg_core_ratio = fg_box_ratio

    triggered = fg_box_ratio >= min_fg_box_ratio and fg_core_ratio >= min_fg_core_ratio
    return triggered, {"fg_box_ratio": fg_box_ratio, "fg_core_ratio": fg_core_ratio}


def _find_occ_candidates_for_frame(
    frame: FrameRecord,
    elevated_classes: set[str],
    dup_thresh: float,
    occ_thresh: float,
    occ_cand_u: float,
    occ_cand_c: float,
    occ_require_larger_fg: bool,
    occ_ignore_same_vru: bool,
    occ_min_area_ratio: float,
) -> list[tuple[BBoxAnnotation, list[BBoxAnnotation], float]]:
    fw = float(max(frame.width, 1))
    fh = float(max(frame.height, 1))
    img_area = fw * fh
    depth_gap_px = max(2.0, 0.005 * fh)
    anns = frame.annotations
    out: list[tuple[BBoxAnnotation, list[BBoxAnnotation], float]] = []

    for i, ann_a in enumerate(anns):
        if ann_a.occluded or ann_a.category in elevated_classes:
            continue
        area_a = max(box_area(ann_a.bbox), 1.0)
        if area_a < occ_min_area_ratio * img_area:
            continue
        occluders: list[BBoxAnnotation] = []
        for j, ann_b in enumerate(anns):
            if i == j or ann_b.category in elevated_classes:
                continue
            iou = compute_iou(ann_a.bbox, ann_b.bbox)
            if iou <= 0.0 or iou >= dup_thresh:
                continue
            if ann_a.category in {"rider", "pedestrian"} and ann_b.category in {"bicycle", "motorcycle"}:
                continue
            if occ_ignore_same_vru and ann_a.category in VULNERABLE_ROAD_USERS and ann_b.category == ann_a.category:
                continue
            if ann_b.bbox[3] >= ann_a.bbox[3] + depth_gap_px:
                occluders.append(ann_b)

        if not occluders:
            continue
        union_cov, _, _ = compute_mask_union_coverage(ann_a, occluders)
        if len(occluders) == 1:
            w_a, h_a = max(1.0, ann_a.width), max(1.0, ann_a.height)
            cx1, cy1 = ann_a.bbox[0] + 0.10 * w_a, ann_a.bbox[1] + 0.10 * h_a
            cx2, cy2 = ann_a.bbox[2] - 0.10 * w_a, ann_a.bbox[3] - 0.10 * h_a
            core_cov = intersection_area([cx1, cy1, cx2, cy2], occluders[0].bbox) / max(1.0, (cx2 - cx1) * (cy2 - cy1))
            fg_ok = (not occ_require_larger_fg) or (box_area(occluders[0].bbox) >= 0.90 * area_a)
            if union_cov >= occ_cand_u and core_cov >= occ_cand_c and fg_ok:
                out.append((ann_a, occluders, union_cov))
        elif union_cov >= occ_thresh:
            out.append((ann_a, occluders, union_cov))

    return out


def refine_batch_geometry_with_sam(
    frames: list[FrameRecord],
    feature_df: pd.DataFrame,
    reasons_map: dict[str, list[SuspectRegion]],
    config: dict[str, Any],
    batch_stats: BatchGeometryStats | None = None,
) -> dict[str, Any]:
    """Run 2-stage candidate-only MobileSAM refinement on OCCLUSION & TRUNCATION conflicts."""
    sig_cfg = config.get("signals", {})
    sam_cfg = sig_cfg.get("sam_refiner", {})
    if not bool(sam_cfg.get("enabled", False)):
        return {"ran": False, "reason": "disabled"}

    if batch_stats is not None and (not batch_stats.has_occluded_attr and not batch_stats.has_truncated_attr):
        return {"ran": False, "reason": "no_occ_or_trunc_attr"}

    guide_cfg = sig_cfg.get("geometry_guideline", {})
    enabled_checks = sig_cfg.get("enabled_checks") or {}
    check_occ = (
        (batch_stats.has_occluded_attr if batch_stats is not None else True)
        and (guide_cfg.get("check_occluded", True) is not False)
        and bool(enabled_checks.get("OCCLUSION_CONFLICT", True))
    )
    check_trunc = (
        (batch_stats.has_truncated_attr if batch_stats is not None else True)
        and (guide_cfg.get("check_truncated", True) is not False)
        and bool(enabled_checks.get("TRUNCATION_CONFLICT", True))
    )
    elevated_classes = batch_stats.elevated_classes if batch_stats is not None else set()

    ignore_top_edge = bool(guide_cfg.get("truncation_ignore_top_edge", True))
    trunc_edges_raw = guide_cfg.get("trunc_edges")
    trunc_edges = (
        [str(e) for e in trunc_edges_raw]
        if trunc_edges_raw is not None
        else (["left", "right", "bottom"] if ignore_top_edge else ["left", "right", "bottom", "top"])
    )
    active_edges = set(trunc_edges)
    trunc_ignore_elevated = bool(guide_cfg.get("truncation_ignore_elevated", True))
    dup_thresh = float(sig_cfg.get("duplicate_iou_threshold", 0.72))
    occ_thresh = float(sig_cfg.get("occlusion_overlap_ratio", 0.32))
    occ_require_larger_fg = bool(guide_cfg.get("occ_single_require_larger_fg", True))
    occ_ignore_same_vru = bool(guide_cfg.get("occ_ignore_same_class_vru", True))
    occ_min_area_ratio = float(guide_cfg.get("occ_min_target_area_ratio", 0.0016))
    occ_max_annotate_ratio = float(guide_cfg.get("occ_max_annotate_ratio", 0.80))
    occ_exempt_over_80 = bool(guide_cfg.get("occ_exempt_over_80", False))
    occ_risk_base = float(guide_cfg.get("occ_risk_base", 10.0))
    trunc_risk_base = float(guide_cfg.get("trunc_risk_base", 8.0))

    trunc_cand_margin = float(sam_cfg.get("trunc_candidate_margin_px", 4.0))
    trunc_mask_dist_max = float(sam_cfg.get("trunc_mask_dist_max_px", 1.0))
    trunc_min_span = float(sam_cfg.get("trunc_mask_min_span_ratio", 0.45))
    trunc_min_border_px = float(sam_cfg.get("trunc_mask_min_border_px", 45.0))
    occ_cand_u = float(sam_cfg.get("occ_candidate_min_union_cov", 0.45))
    occ_cand_c = float(sam_cfg.get("occ_candidate_min_core_cov", 0.38))
    occ_fg_box_min = float(sam_cfg.get("occ_fg_mask_min_box_ratio", 0.35))
    occ_fg_core_min = float(sam_cfg.get("occ_fg_mask_min_core_ratio", 0.28))

    # Stage 1: CPU candidate discovery
    cand_by_fid: dict[str, dict[str, Any]] = {}
    for frame in frames:
        if not frame.image_path or not Path(frame.image_path).exists():
            continue
        fw = float(max(frame.width, 1))
        fh = float(max(frame.height, 1))
        img_area = fw * fh
        min_trunc_area = max(12000.0, float(guide_cfg.get("min_truncation_area_ratio", 0.013)) * img_area)

        trunc_cands: list[BBoxAnnotation] = []
        if check_trunc:
            for ann in frame.annotations:
                if ann.truncated:
                    continue
                if trunc_ignore_elevated and ann.category in elevated_classes:
                    continue
                if max(box_area(ann.bbox), 1.0) <= min_trunc_area:
                    continue
                dists: list[float] = []
                if "left" in active_edges:
                    dists.append(ann.bbox[0])
                if "right" in active_edges:
                    dists.append(fw - ann.bbox[2])
                if "bottom" in active_edges:
                    dists.append(fh - ann.bbox[3])
                if "top" in active_edges:
                    dists.append(ann.bbox[1])
                if dists and min(dists) <= trunc_cand_margin:
                    trunc_cands.append(ann)

        occ_cands: list[tuple[BBoxAnnotation, list[BBoxAnnotation], float]] = []
        if check_occ:
            occ_cands = _find_occ_candidates_for_frame(
                frame=frame,
                elevated_classes=elevated_classes,
                dup_thresh=dup_thresh,
                occ_thresh=occ_thresh,
                occ_cand_u=occ_cand_u,
                occ_cand_c=occ_cand_c,
                occ_require_larger_fg=occ_require_larger_fg,
                occ_ignore_same_vru=occ_ignore_same_vru,
                occ_min_area_ratio=occ_min_area_ratio,
            )

        if trunc_cands or occ_cands:
            req_ids: set[int] = {a.ann_id for a in trunc_cands}
            for tgt, fg_list, _ in occ_cands:
                req_ids.add(tgt.ann_id)
                for fg in fg_list:
                    req_ids.add(fg.ann_id)
            cand_by_fid[frame.image_id] = {
                "frame": frame,
                "trunc_cands": trunc_cands,
                "occ_cands": occ_cands,
                "req_ids": sorted(req_ids),
            }

    if not cand_by_fid:
        return {"ran": False, "reason": "no_candidates", "candidate_frames": 0}

    sam = _get_sam_model(sam_cfg.get("weights_path", "models/mobile_sam.pt"))
    if sam is None:
        return {"ran": False, "reason": "weights_or_sam_unavailable", "candidate_frames": len(cand_by_fid)}

    import torch

    dev = 0 if torch.cuda.is_available() else "cpu"
    row_idx_by_fid = {str(fid): idx for idx, fid in enumerate(feature_df["image_id"].tolist())}
    total_boxes = 0

    with torch.no_grad():
        for fid, pkg in cand_by_fid.items():
            cand_frame: FrameRecord = pkg["frame"]
            cand_ann_ids: list[int] = pkg["req_ids"]
            ann_map = {a.ann_id: a for a in cand_frame.annotations}
            H, W = int(cand_frame.height), int(cand_frame.width)
            bboxes = [
                [
                    max(0.0, float(ann_map[aid].bbox[0])),
                    max(0.0, float(ann_map[aid].bbox[1])),
                    min(float(W), float(ann_map[aid].bbox[2])),
                    min(float(H), float(ann_map[aid].bbox[3])),
                ]
                for aid in cand_ann_ids
            ]
            total_boxes += len(bboxes)
            res = sam.predict(str(cand_frame.image_path), bboxes=bboxes, device=dev, verbose=False)[0]
            masks_by_aid: dict[int, np.ndarray] = {}
            if res.masks is not None and res.masks.data is not None:
                raw_m = res.masks.data.detach().cpu().numpy()
                for k, aid in enumerate(cand_ann_ids):
                    if k >= len(raw_m):
                        break
                    m = raw_m[k] > 0.5
                    if m.shape != (H, W):
                        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                    masks_by_aid[aid] = m

            new_regions: list[SuspectRegion] = []
            n_trunc = 0
            sam_trunc_max_span = 0.0
            sam_trunc_min_dist = 999.0
            for ann in pkg["trunc_cands"]:
                ok, info = evaluate_sam_truncation_mask(
                    masks_by_aid.get(ann.ann_id),
                    ann.bbox,
                    fw=W,
                    fh=H,
                    ignore_top_edge=ignore_top_edge,
                    max_mask_dist_px=trunc_mask_dist_max,
                    min_span_ratio=trunc_min_span,
                    min_border_px=trunc_min_border_px,
                    trunc_edges=trunc_edges,
                )
                sam_trunc_max_span = max(sam_trunc_max_span, float(info["mask_border_span_ratio"]))
                sam_trunc_min_dist = min(sam_trunc_min_dist, float(info["mask_dist_to_edge_px"]))
                if ok:
                    n_trunc += 1
                    new_regions.append(
                        SuspectRegion(
                            issue_type="TRUNCATION_CONFLICT",
                            severity="LOW",
                            risk_contribution=trunc_risk_base,
                            bbox_hint=ann.bbox,
                            annotation_id=ann.ann_id,
                            target_class=ann.category,
                            pattern_key=f"TRUNCATION_CONFLICT:{ann.category}",
                            message_vi=(
                                f"[SAM] Box #{ann.ann_id} ('{ann.category}') chạm cắt phẳng mép khung hình "
                                f"(span={info['mask_border_span_ratio']:.2f}, mask_dist={info['mask_dist_to_edge_px']:.0f}px) "
                                f"nhưng đang để cờ truncated = False"
                            ),
                        )
                    )

            n_occ = 0
            sam_occ_max_fg_ratio = 0.0
            sam_occ_max_core_ratio = 0.0
            for tgt, fg_list, _ in pkg["occ_cands"]:
                fg_ms = [masks_by_aid[fg.ann_id] for fg in fg_list if fg.ann_id in masks_by_aid]
                ok, info = evaluate_sam_occlusion_masks(
                    tgt.bbox,
                    fg_ms,
                    min_fg_box_ratio=occ_fg_box_min,
                    min_fg_core_ratio=occ_fg_core_min,
                )
                fg_box_r = float(info["fg_box_ratio"])
                fg_core_r = float(info["fg_core_ratio"])
                sam_occ_max_fg_ratio = max(sam_occ_max_fg_ratio, fg_box_r)
                sam_occ_max_core_ratio = max(sam_occ_max_core_ratio, fg_core_r)
                if ok and occ_exempt_over_80 and fg_box_r > occ_max_annotate_ratio:
                    ok = False
                if ok:
                    n_occ += 1
                    over80_note = " (>80% theo mốc Guideline)" if fg_box_r > occ_max_annotate_ratio else ""
                    new_regions.append(
                        SuspectRegion(
                            issue_type="OCCLUSION_CONFLICT",
                            severity="MEDIUM" if fg_box_r >= 0.65 else "LOW",
                            risk_contribution=round(occ_risk_base + 8.0 * min(1.0, fg_box_r), 2),
                            bbox_hint=tgt.bbox,
                            annotation_id=tgt.ann_id,
                            target_class=tgt.category,
                            pattern_key=f"OCCLUSION_CONFLICT:{tgt.category}",
                            message_vi=(
                                f"[SAM] Box #{tgt.ann_id} ('{tgt.category}') bị mask vật thể phía trước che "
                                f"{fg_box_r * 100:.0f}% (lõi {fg_core_r * 100:.0f}%){over80_note} nhưng đang để cờ occluded = False"
                            ),
                        )
                    )

            existing = reasons_map.get(fid, [])
            kept = [r for r in existing if r.issue_type not in {"TRUNCATION_CONFLICT", "OCCLUSION_CONFLICT"}]
            merged_reasons = sorted(kept + new_regions, key=lambda r: r.risk_contribution, reverse=True)
            reasons_map[fid] = merged_reasons

            ridx = row_idx_by_fid.get(fid)
            if ridx is not None:
                n_dup = float(feature_df.at[ridx, "geom_duplicate_count"])
                n_persp = float(feature_df.at[ridx, "geom_perspective_outlier_count"])
                feature_df.at[ridx, "geom_trunc_conflict_count"] = float(n_trunc)
                feature_df.at[ridx, "geom_occ_conflict_count"] = float(n_occ)
                feature_df.at[ridx, "geom_total_rule_violations"] = float(n_trunc + n_occ + n_dup + n_persp)
                feature_df.at[ridx, "total_suspect_regions"] = float(len(merged_reasons))
                feature_df.at[ridx, "sam_trunc_max_span"] = float(sam_trunc_max_span)
                feature_df.at[ridx, "sam_trunc_min_dist"] = float(sam_trunc_min_dist)
                feature_df.at[ridx, "sam_occ_max_fg_ratio"] = float(sam_occ_max_fg_ratio)
                feature_df.at[ridx, "sam_occ_max_core_ratio"] = float(sam_occ_max_core_ratio)

    return {"ran": True, "candidate_frames": len(cand_by_fid), "candidate_boxes": total_boxes}
