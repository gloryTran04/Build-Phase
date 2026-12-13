"""Signal Stream 1: Context-Calibrated Detector + SAHI Disagreement & Cleanlab Margin."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.config import VULNERABLE_ROAD_USERS
from src.schemas import FrameRecord, ModelPrediction, SuspectRegion
from src.signals.geometry_rules import compute_ioa, compute_iou, intersection_area


@dataclass
class MergedPrediction:
    """Consolidated prediction combining full-frame and SAHI sliced detections."""

    category: str
    bbox: list[float]
    confidence: float
    class_probs: dict[str, float]
    has_full: bool
    has_sahi: bool


def compute_boundary_edge_metrics(
    ann_box: list[float],
    pred_box: list[float],
) -> dict[str, float]:
    """Multi-edge alignment metrics between an annotation and a reference prediction box.

    Separates 1-side occlusion disagreement (only 1 edge off -> sym4 ~ 0) from truly loose/tight
    boxes where all 4 edges are expanded or shrunk together.
    """
    ax1, ay1, ax2, ay2 = ann_box
    px1, py1, px2, py2 = pred_box
    aw = max(ax2 - ax1, 1.0)
    ah = max(ay2 - ay1, 1.0)
    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)
    rw = max(aw, pw)
    rh = max(ah, ph)

    # Positive margin = annotation extends beyond the prediction on that side (loose).
    margins = [(px1 - ax1) / rw, (ax2 - px2) / rw, (py1 - ay1) / rh, (ay2 - py2) / rh]
    pos_m = sorted(max(0.0, m) for m in margins)
    neg_m = sorted(max(0.0, -m) for m in margins)
    abs_m = sorted(abs(m) for m in margins)
    px_diffs = sorted([abs(ax1 - px1), abs(ay1 - py1), abs(ax2 - px2), abs(ay2 - py2)])

    iou = compute_iou(ann_box, pred_box)
    ioa = compute_ioa(ann_box, pred_box)
    area_ratio = (aw * ah) / max(pw * ph, 1.0)
    return {
        "iou": iou,
        "ioa": ioa,
        "c_gap": max(0.0, ioa - iou),
        "log_scale": abs(math.log(max(area_ratio, 1e-3))),
        "sym3": max(pos_m[1], neg_m[1]),
        "sym4": max(pos_m[0], neg_m[0]),
        "edge_abs_2nd": abs_m[1],
        "edge_px_2nd": px_diffs[1],
        "edge_px_mean": 0.25 * sum(px_diffs),
        "edge_px_max": px_diffs[3],
    }


def _merge_full_and_sahi_predictions(predictions: list[ModelPrediction]) -> list[MergedPrediction]:
    """Merge overlapping full-frame and SAHI predictions so dual-confirmed boxes boost trust."""
    if not predictions:
        return []

    sorted_preds = sorted(predictions, key=lambda p: p.confidence, reverse=True)
    merged: list[MergedPrediction] = []

    for pred in sorted_preds:
        matched_existing: MergedPrediction | None = None
        for m in merged:
            if m.category == pred.category and compute_iou(m.bbox, pred.bbox) >= 0.52:
                matched_existing = m
                break

        if matched_existing is None:
            merged.append(
                MergedPrediction(
                    category=pred.category,
                    bbox=list(pred.bbox),
                    confidence=pred.confidence,
                    class_probs=dict(pred.class_probs),
                    has_full=(pred.source == "full"),
                    has_sahi=(pred.source == "sahi"),
                )
            )
        else:
            # Fuse coordinates weighted by confidence & record cross-source confirmation
            w1 = matched_existing.confidence
            w2 = pred.confidence
            matched_existing.bbox = [(matched_existing.bbox[k] * w1 + pred.bbox[k] * w2) / (w1 + w2) for k in range(4)]
            matched_existing.confidence = max(matched_existing.confidence, pred.confidence)
            matched_existing.has_full = matched_existing.has_full or (pred.source == "full")
            matched_existing.has_sahi = matched_existing.has_sahi or (pred.source == "sahi")

    return merged


def _calibrated_threshold(
    pred: MergedPrediction,
    frame: FrameRecord,
    config: dict[str, Any],
) -> float:
    """Compute context-calibrated confidence floor to suppress night/rain/glare false alarms."""
    sig_cfg = config["signals"]
    base = float(sig_cfg["base_class_thresholds"].get(pred.category, 0.48))
    shifts = sig_cfg["weather_lighting_threshold_shift"]

    sa = frame.scene_attrs
    time_shift = float(shifts.get(sa.timeofday, 0.0))
    weather_shift = float(shifts.get(sa.weather, 0.0))
    glare_shift = min(0.08, sa.glare_ratio * 0.35)

    env_shift = time_shift + weather_shift + glare_shift
    if pred.has_full and pred.has_sahi:
        # Cross-confirmed by both full-frame & SAHI zoomed slice -> much higher reliability
        env_shift *= 0.25
    elif pred.has_sahi and not pred.has_full:
        # Dedicated small-object SAHI slice -> moderate local contrast invariance
        env_shift *= 0.40

    return min(0.82, base + env_shift)


def evaluate_model_disagreement(
    frame: FrameRecord,
    config: dict[str, Any],
) -> tuple[dict[str, float], list[SuspectRegion]]:
    """Match human labels against calibrated detector + SAHI predictions via Hungarian matching."""
    sig_cfg = config["signals"]
    match_iou_min = float(sig_cfg.get("matching_iou_threshold", 0.35))
    good_iou_default = float(sig_cfg.get("good_boundary_iou", 0.62))
    per_class_good_iou: dict[str, float] = {
        str(k): float(v) for k, v in (sig_cfg.get("per_class_good_boundary_iou") or {}).items()
    }
    boundary_min_conf = float(sig_cfg.get("boundary_min_conf", 0.64))
    boundary_sym_max_iou = float(sig_cfg.get("boundary_sym_max_iou", 0.64))
    boundary_sym4_min = float(sig_cfg.get("boundary_sym4_min", 0.075))
    boundary_sym_min_conf = float(sig_cfg.get("boundary_sym_min_conf", 0.52))
    boundary_min_edge_px_2nd = float(sig_cfg.get("boundary_min_edge_px_2nd", 1.5))
    enabled_checks = sig_cfg.get("enabled_checks") or {}
    check_missing = bool(enabled_checks.get("MISSING_OBJECT", True))
    check_swap = bool(enabled_checks.get("CLASS_CONFUSION", True))
    check_boundary = bool(enabled_checks.get("BOUNDARY_MISMATCH", True))
    check_ghost = bool(enabled_checks.get("GHOST_BOX", True))
    min_ghost_area_px = float(sig_cfg.get("min_ghost_area_px", 220.0))
    suppress_occ_trunc_ghost = bool(sig_cfg.get("suppress_occluded_truncated_ghost", True))
    min_missing_area_vehicle = float(sig_cfg.get("min_missing_area_vehicle_px", 220.0))
    min_missing_area_small = float(sig_cfg.get("min_missing_area_small_px", 100.0))
    single_source_car_shift = float(sig_cfg.get("single_source_car_shift", 0.06))
    # Guideline scope: classes the annotation guideline requires (empty = all classes)
    allowed_classes: set[str] = {str(c) for c in (sig_cfg.get("allowed_classes") or [])}
    safety_map: dict[str, float] = config["bdd100k"]["safety_weights"]

    confusion_set: set[tuple[str, str]] = set()
    for a, b in config["bdd100k"]["confusion_pairs"]:
        confusion_set.add((str(a), str(b)))
        confusion_set.add((str(b), str(a)))

    anns = frame.annotations
    merged_preds = _merge_full_and_sahi_predictions(frame.predictions)
    reasons: list[SuspectRegion] = []

    n_anns = len(anns)
    n_preds = len(merged_preds)

    # Hungarian bipartite matching maximizing IoU + class compatibility bonus
    matched_ann_indices: set[int] = set()
    matched_pred_indices: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    if n_anns > 0 and n_preds > 0:
        cost = np.zeros((n_anns, n_preds), dtype=np.float64)
        iou_mat = np.zeros((n_anns, n_preds), dtype=np.float64)
        for i, ann in enumerate(anns):
            for j, pred in enumerate(merged_preds):
                iou = compute_iou(ann.bbox, pred.bbox)
                iou_mat[i, j] = iou
                if iou >= 0.28:
                    cls_bonus = (
                        0.15
                        if ann.category == pred.category
                        else (0.06 if (ann.category, pred.category) in confusion_set else 0.0)
                    )
                    cost[i, j] = -(iou + cls_bonus)
                else:
                    cost[i, j] = 10.0

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= match_iou_min:
                matched_ann_indices.add(int(r))
                matched_pred_indices.add(int(c))
                matches.append((int(r), int(c), float(iou_mat[r, c])))

        # Stage-2 same-class sloppy-box recovery (0.12 <= IoU < match_iou_min or nested IoA >= 0.80)
        unmatched_r = [i for i in range(n_anns) if i not in matched_ann_indices]
        unmatched_c = [j for j in range(n_preds) if j not in matched_pred_indices]
        if unmatched_r and unmatched_c:
            s2_candidates: list[tuple[float, int, int, float]] = []
            for r in unmatched_r:
                ann_r = anns[r]
                for c in unmatched_c:
                    pred_c = merged_preds[c]
                    if ann_r.category != pred_c.category:
                        continue
                    iou_rc = float(iou_mat[r, c])
                    ioa_rc = compute_ioa(ann_r.bbox, pred_c.bbox) if iou_rc > 0.0 else 0.0
                    if iou_rc >= 0.12 or (iou_rc >= 0.05 and ioa_rc >= 0.80):
                        other_ov = max(
                            (float(iou_mat[k, c]) for k in matched_ann_indices),
                            default=0.0,
                        )
                        if other_ov < 0.30:
                            s2_candidates.append((iou_rc + 0.35 * ioa_rc, r, c, iou_rc))
            s2_candidates.sort(reverse=True)
            for _, r, c, iou_rc in s2_candidates:
                if r in matched_ann_indices or c in matched_pred_indices:
                    continue
                matched_ann_indices.add(r)
                matched_pred_indices.add(c)
                matches.append((r, c, iou_rc))

    fw = float(max(frame.width, 1))
    fh = float(max(frame.height, 1))
    res_scale = (fw * fh) / (1280.0 * 720.0)
    px_scale = min(fw / 1280.0, fh / 720.0)

    missing_risk_sum = 0.0
    missing_max_excess = 0.0
    missing_count = 0
    sahi_missing_count = 0

    class_conflict_sum = 0.0
    class_conflict_max_margin = 0.0
    class_conflict_count = 0

    boundary_gap_sum = 0.0
    boundary_min_iou = 1.0
    boundary_bad_count = 0

    ghost_box_count = 0
    max_safety_weighted_issue = 0.0

    # 1. Inspect unmatched predictions -> Suspected MISSING_OBJECT
    tight_matched_anns = {r for r, _, m_iou in matches if m_iou >= 0.65}
    veh_set = {"car", "truck", "bus", "train"}
    for j, pred in enumerate(merged_preds):
        if j in matched_pred_indices:
            continue
        if allowed_classes and pred.category not in allowed_classes:
            continue  # out of guideline scope: annotators are not asked to label this class
        # Suppress unlabeled tiny horizon objects outside typical BDD100K annotation floor
        pred_w = max(0.0, pred.bbox[2] - pred.bbox[0])
        pred_h = max(0.0, pred.bbox[3] - pred.bbox[1])
        pred_area = pred_w * pred_h
        min_area_req = (
            max(min_missing_area_vehicle, 340.0 * res_scale)
            if pred.category in veh_set
            else max(min_missing_area_small, 150.0 * res_scale)
        )
        if pred_area < min_area_req:
            continue
        votes = float((pred.class_probs or {}).get("__votes__", 1.0))
        dual_sc = float((pred.class_probs or {}).get("__dual_scale__", 0.0)) > 0.5
        strong_cons = (votes >= 2.0 or (pred.has_full and pred.has_sahi)) and pred.confidence >= 0.72

        # Suppress overlapping or nested sub-part predictions inside an already labeled human box
        blocked_ov = False
        for a_idx, a in enumerate(anns):
            ov_iou = compute_iou(pred.bbox, a.bbox)
            iou_cap = 0.50 if (strong_cons and a_idx in tight_matched_anns) else 0.32
            if ov_iou >= iou_cap:
                blocked_ov = True
                break
        if blocked_ov:
            continue

        pred_is_veh = pred.category in veh_set
        blocked_ioa = False
        for a in anns:
            ioa_in = intersection_area(pred.bbox, a.bbox) / max(pred_area, 1.0)
            same_grp = (a.category == pred.category) or (pred_is_veh and a.category in veh_set)
            if ioa_in >= (0.58 if same_grp else 0.88):
                blocked_ioa = True
                break
        if blocked_ioa:
            continue

        thresh = _calibrated_threshold(pred, frame, config)
        if pred.category == "car" and not (pred.has_full and pred.has_sahi) and not (votes >= 2.0 and dual_sc):
            thresh = min(0.92, thresh + single_source_car_shift)
        excess = pred.confidence - thresh
        min_excess = (
            0.09 if (pred.category in {"traffic sign", "traffic light"} and pred_area < 950.0 * res_scale) else 0.02
        )
        if check_missing and excess > min_excess:
            missing_count += 1
            if pred.has_sahi:
                sahi_missing_count += 1
            safety_w = float(safety_map.get(pred.category, 1.0))
            ego_close_boost = 1.25 if (pred.category in VULNERABLE_ROAD_USERS and pred.bbox[3] > 460) else 1.0
            contrib = (16.0 + 52.0 * excess) * safety_w * ego_close_boost
            missing_risk_sum += contrib
            missing_max_excess = max(missing_max_excess, excess)
            max_safety_weighted_issue = max(max_safety_weighted_issue, contrib)

            src_tag = "SAHI cắt lát vật thể nhỏ" if (pred.has_sahi and not pred.has_full) else "Model hiệu chuẩn"
            src_tag_en = "SAHI small-object slicing" if (pred.has_sahi and not pred.has_full) else "Calibrated model"
            sev = "CRITICAL" if (pred.category in VULNERABLE_ROAD_USERS or contrib >= 34.0) else "HIGH"
            cx = int(0.5 * (pred.bbox[0] + pred.bbox[2]))
            cy = int(0.5 * (pred.bbox[1] + pred.bbox[3]))
            pos_vi = "bên trái" if cx < 425 else ("giữa đường" if cx < 855 else "bên phải")
            pos_en = "on the left" if cx < 425 else ("in the middle of the road" if cx < 855 else "on the right")
            reasons.append(
                SuspectRegion(
                    issue_type="MISSING_OBJECT",
                    severity=sev,
                    risk_contribution=round(contrib, 2),
                    bbox_hint=[round(v, 1) for v in pred.bbox],
                    annotation_id=None,
                    target_class=pred.category,
                    pattern_key=f"MISSING_OBJECT:{pred.category}:{frame.scene_attrs.timeofday}",
                    message_vi=(
                        f"Nghi bỏ sót 1 '{pred.category}' ở vùng {pos_vi} (tâm x={cx}, y={cy}; "
                        f"{src_tag} tự tin {pred.confidence * 100:.0f}%)"
                    ),
                    message_en=(
                        f"Possible missing '{pred.category}' {pos_en} (center x={cx}, y={cy}; "
                        f"{src_tag_en} confidence {pred.confidence * 100:.0f}%)"
                    ),
                )
            )

    ambiguous_heavy_vehicles = {
        ("truck", "car"),
        ("car", "truck"),
        ("bus", "truck"),
        ("truck", "bus"),
        ("bus", "car"),
        ("car", "bus"),
    }
    small_overhead_pair = {
        ("traffic light", "traffic sign"),
        ("traffic sign", "traffic light"),
    }

    # 2. Inspect matched pairs -> CLASS_CONFUSION & BOUNDARY_MISMATCH
    for ann_idx, pred_idx, iou in matches:
        ann = anns[ann_idx]
        pred = merged_preds[pred_idx]
        safety_w = max(
            float(safety_map.get(ann.category, 1.0)),
            float(safety_map.get(pred.category, 1.0)),
        )

        # 2a. Neighbor- & Resolution-Aware Class Confusion Margin
        if (
            check_swap
            and ann.category != pred.category
            and iou >= 0.46
            and (not allowed_classes or pred.category in allowed_classes)
        ):
            pair = (ann.category, pred.category)
            min_cls_area = (260.0 if pair in small_overhead_pair else 160.0) * res_scale
            neighbor_same = any(
                k != ann_idx and anns[k].category == pred.category and compute_iou(anns[k].bbox, pred.bbox) >= 0.28
                for k in range(n_anns)
            )
            if ann.area >= min_cls_area and not neighbor_same:
                p_pred = float(pred.class_probs.get(pred.category, pred.confidence))
                p_human = float(pred.class_probs.get(ann.category, max(0.01, 1.0 - pred.confidence)))
                margin = p_pred - p_human
                is_known_pair = pair in confusion_set
                is_ambig_heavy = pair in ambiguous_heavy_vehicles
                min_req_margin = 0.54 if is_ambig_heavy else (0.28 if is_known_pair else 0.42)
                if (ann.occluded or ann.truncated) and ann.area < 900.0 * res_scale:
                    min_req_margin += 0.08

                if margin >= min_req_margin:
                    class_conflict_count += 1
                    pair_boost = 1.25 if is_known_pair else 1.0
                    contrib = (14.0 + 28.0 * margin) * safety_w * pair_boost
                    class_conflict_sum += contrib
                    class_conflict_max_margin = max(class_conflict_max_margin, margin)
                    max_safety_weighted_issue = max(max_safety_weighted_issue, contrib)

                    sev = "CRITICAL" if contrib >= 34.0 else "HIGH"
                    reasons.append(
                        SuspectRegion(
                            issue_type="CLASS_CONFUSION",
                            severity=sev,
                            risk_contribution=round(contrib, 2),
                            bbox_hint=ann.bbox,
                            annotation_id=ann.ann_id,
                            target_class=pred.category,
                            pattern_key=f"CLASS_CONFUSION:{ann.category}->{pred.category}",
                            message_vi=(
                                f"Box #{ann.ann_id} đang gán '{ann.category}' nhưng nghi nhầm với "
                                f"'{pred.category}' (Cleanlab margin = {margin:.2f})"
                            ),
                            message_en=(
                                f"Box #{ann.ann_id} is labeled '{ann.category}' but looks like "
                                f"'{pred.category}' (Cleanlab margin = {margin:.2f})"
                            ),
                        )
                    )

        # 2b. Poor Boundary Localization (Stage-2 severe, Stage-1 pixel error, or 4-edge symmetric)
        if check_boundary and ann.category == pred.category:
            good_iou = per_class_good_iou.get(ann.category, good_iou_default)
            pred_area = max(1.0, (pred.bbox[2] - pred.bbox[0]) * (pred.bbox[3] - pred.bbox[1]))
            max_pair_area = max(ann.area, pred_area)
            em = compute_boundary_edge_metrics(ann.bbox, pred.bbox)
            mean_edge_px = em["edge_px_mean"]
            max_edge_px = em["edge_px_max"]
            gap = max(0.0, good_iou - iou)

            # All 4 edges expanded/shrunk together: a truly loose/tight box, not 1-side occlusion.
            is_symmetric_mismatch = (
                iou < min(boundary_sym_max_iou, good_iou)
                and em["sym4"] >= boundary_sym4_min
                and em["edge_px_2nd"] >= boundary_min_edge_px_2nd * px_scale
                and max_pair_area >= 250.0 * res_scale
                and pred.confidence >= boundary_sym_min_conf
            )

            # One-sided disagreement on an occluded/truncated box is the occluder, not a bad boundary;
            # those boxes are only flagged by the symmetric 4-edge rule above.
            is_attr_flagged = ann.occluded or ann.truncated
            is_severe_s2 = (
                not is_attr_flagged
                and iou < match_iou_min
                and max_pair_area >= 320.0 * res_scale
                and mean_edge_px >= 6.0 * px_scale
                and pred.confidence >= 0.58
            )
            occ_gap_extra = 0.04 if is_attr_flagged else 0.0
            is_stage1_bad = (
                not is_attr_flagged
                and max_pair_area >= 480.0 * res_scale
                and mean_edge_px >= 6.5 * px_scale
                and max_edge_px >= 10.5 * px_scale
                and iou < (good_iou - occ_gap_extra)
                and pred.confidence >= boundary_min_conf
                and gap >= (0.09 + occ_gap_extra)
            )
            if is_severe_s2 or is_stage1_bad or is_symmetric_mismatch:
                boundary_bad_count += 1
                boundary_min_iou = min(boundary_min_iou, iou)
                contrib = (10.0 + 48.0 * max(gap, em["sym4"])) * (0.85 + 0.15 * safety_w)
                boundary_gap_sum += contrib
                max_safety_weighted_issue = max(max_safety_weighted_issue, contrib)

                area_ratio = (ann.width * ann.height) / pred_area
                shape_desc = (
                    "vẽ quá rộng (loose box)"
                    if area_ratio > 1.22
                    else ("cắt quá hẹp (tight box)" if area_ratio < 0.80 else "lệch tâm viền")
                )
                shape_en = (
                    "too loose" if area_ratio > 1.22 else ("too tight" if area_ratio < 0.80 else "shifted off-center")
                )
                reasons.append(
                    SuspectRegion(
                        issue_type="BOUNDARY_MISMATCH",
                        severity="HIGH" if iou < 0.48 or em["sym4"] >= 0.14 else "MEDIUM",
                        risk_contribution=round(contrib, 2),
                        bbox_hint=ann.bbox,
                        annotation_id=ann.ann_id,
                        target_class=ann.category,
                        pattern_key=f"BOUNDARY_MISMATCH:{ann.category}",
                        message_vi=(
                            f"Box #{ann.ann_id} ('{ann.category}') nghi {shape_desc} "
                            f"(IoU={iou:.2f}, lệch đều 4 cạnh={em['sym4'] * 100:.0f}%)"
                        ),
                        message_en=(
                            f"Box #{ann.ann_id} ('{ann.category}') looks {shape_en} "
                            f"(IoU={iou:.2f}, 4-edge offset={em['sym4'] * 100:.0f}%)"
                        ),
                    )
                )

    # 3. Inspect unmatched human boxes -> Suspected GHOST_BOX (only in detector high-recall regime)
    is_low_vis_scene = frame.scene_attrs.timeofday == "night" or frame.scene_attrs.weather in {
        "rainy",
        "foggy",
        "snowy",
    }
    for i, ann in enumerate(anns):
        if i in matched_ann_indices:
            continue
        eff_min_ghost = max(
            min_ghost_area_px,
            (4800.0 if ann.category in {"traffic sign", "traffic light"} else 2600.0) * res_scale,
        )
        if is_low_vis_scene and ann.bbox[3] >= 0.42 * fh:
            eff_min_ghost = max(eff_min_ghost, 4800.0 * res_scale)
        if (ann.width * ann.height) < eff_min_ghost or min(ann.width, ann.height) < 32.0 * px_scale:
            continue
        if suppress_occ_trunc_ghost and (ann.occluded or ann.truncated):
            continue
        max_any_iou = max((compute_iou(ann.bbox, p.bbox) for p in frame.predictions), default=0.0)
        if check_ghost and max_any_iou < 0.06 and len(frame.predictions) >= 2:
            ghost_box_count += 1
            contrib = 20.0
            max_safety_weighted_issue = max(max_safety_weighted_issue, contrib)
            reasons.append(
                SuspectRegion(
                    issue_type="GHOST_BOX",
                    severity="HIGH",
                    risk_contribution=contrib,
                    bbox_hint=ann.bbox,
                    annotation_id=ann.ann_id,
                    target_class=ann.category,
                    pattern_key=f"GHOST_BOX:{ann.category}",
                    message_vi=(
                        f"Box #{ann.ann_id} ('{ann.category}') không khớp bất kỳ tín hiệu vật thể nào "
                        f"(Nghi vẽ dư / nhầm bóng phản chiếu)"
                    ),
                    message_en=(
                        f"Box #{ann.ann_id} ('{ann.category}') matches no object signal "
                        f"(possible extra box or reflection)"
                    ),
                )
            )

    # Also compute Naive Single-Model mismatch score (using ONLY uncalibrated 'full' predictions > 0.45)
    # Used strictly by SingleModelNaiveRanker baseline for apples-to-apples comparison
    naive_full_preds = [p for p in frame.predictions if p.source == "full" and p.confidence >= 0.45]
    naive_count_diff = abs(len(naive_full_preds) - len(anns))

    features = {
        "mdl_missing_count": float(missing_count),
        "mdl_sahi_missing_count": float(sahi_missing_count),
        "mdl_missing_risk_sum": float(missing_risk_sum),
        "mdl_missing_max_excess": float(missing_max_excess),
        "mdl_class_conflict_count": float(class_conflict_count),
        "mdl_class_conflict_sum": float(class_conflict_sum),
        "mdl_class_max_margin": float(class_conflict_max_margin),
        "mdl_boundary_bad_count": float(boundary_bad_count),
        "mdl_boundary_gap_sum": float(boundary_gap_sum),
        "mdl_boundary_min_iou": float(boundary_min_iou),
        "mdl_ghost_box_count": float(ghost_box_count),
        "mdl_max_safety_issue": float(max_safety_weighted_issue),
        "naive_full_count_diff": float(naive_count_diff),
    }
    return features, reasons
