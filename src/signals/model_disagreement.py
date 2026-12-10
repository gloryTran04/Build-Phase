"""Signal Stream 1: Context-Calibrated Detector + SAHI Disagreement & Cleanlab Margin."""

from __future__ import annotations

from dataclasses import dataclass
import math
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
    full_conf: float = 0.0
    sahi_conf: float = 0.0


def compute_boundary_edge_metrics(
    ann_box: list[float],
    pred_box: list[float],
) -> dict[str, float]:
    """Compute universal multi-edge alignment metrics between annotation and prediction boxes.

    Separates 1-side occlusion disagreement (only 1 edge off -> sym4 ~ 0) from true
    loose/tight boxes (3-4 edges expanded/shrunk together) and shifted boxes.
    """
    ax1, ay1, ax2, ay2 = ann_box
    px1, py1, px2, py2 = pred_box
    aw = max(ax2 - ax1, 1.0)
    ah = max(ay2 - ay1, 1.0)
    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)
    rw = max(aw, pw)
    rh = max(ah, ph)

    margins = [
        (px1 - ax1) / rw,
        (ax2 - px2) / rw,
        (py1 - ay1) / rh,
        (ay2 - py2) / rh,
    ]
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
                    full_conf=float(pred.confidence) if pred.source == "full" else 0.0,
                    sahi_conf=float(pred.confidence) if pred.source == "sahi" else 0.0,
                )
            )
        else:
            # Fuse coordinates weighted by confidence & record cross-source confirmation
            w1 = matched_existing.confidence
            w2 = pred.confidence
            matched_existing.bbox = [
                (matched_existing.bbox[k] * w1 + pred.bbox[k] * w2) / (w1 + w2)
                for k in range(4)
            ]
            matched_existing.confidence = max(matched_existing.confidence, pred.confidence)
            matched_existing.has_full = matched_existing.has_full or (pred.source == "full")
            matched_existing.has_sahi = matched_existing.has_sahi or (pred.source == "sahi")
            if pred.source == "full":
                matched_existing.full_conf = max(matched_existing.full_conf, float(pred.confidence))
            elif pred.source == "sahi":
                matched_existing.sahi_conf = max(matched_existing.sahi_conf, float(pred.confidence))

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
    boundary_sym_max_iou = float(sig_cfg.get("boundary_sym_max_iou", 0.58))
    boundary_sym4_min = float(sig_cfg.get("boundary_sym4_min", 0.10))
    boundary_sym_min_conf = float(sig_cfg.get("boundary_sym_min_conf", 0.62))
    boundary_min_edge_px_2nd = float(sig_cfg.get("boundary_min_edge_px_2nd", 2.0))
    boundary_shift_max_iou = float(sig_cfg.get("boundary_shift_max_iou", 0.45))
    boundary_shift_min_conf = float(sig_cfg.get("boundary_shift_min_conf", 0.78))
    min_ghost_area_px = float(sig_cfg.get("min_ghost_area_px", 220.0))
    enable_ghost_alerts = bool(sig_cfg.get("enable_ghost_box_alerts", False))
    suppress_occ_trunc_ghost = bool(sig_cfg.get("suppress_occluded_truncated_ghost", True))
    min_missing_area_vehicle = float(sig_cfg.get("min_missing_area_vehicle_px", 480.0))
    min_missing_area_small = float(sig_cfg.get("min_missing_area_small_px", 180.0))
    missing_min_area_by_class: dict[str, float] = {
        str(k): float(v) for k, v in (sig_cfg.get("missing_min_area_by_class") or {}).items()
    }
    missing_require_dual = bool(sig_cfg.get("missing_require_dual_scale", True))
    missing_big_full_area = float(sig_cfg.get("missing_big_full_rescue_area_px", 8000.0))
    missing_big_full_conf = float(sig_cfg.get("missing_big_full_rescue_conf", 0.84))
    missing_sahi_rescue_conf = float(sig_cfg.get("missing_single_sahi_rescue_conf", 0.80))
    single_source_car_shift = float(sig_cfg.get("single_source_car_shift", 0.06))
    swap_require_dual = bool(sig_cfg.get("class_swap_require_dual_scale", True))
    swap_same_veto = float(sig_cfg.get("class_swap_same_class_veto_conf", 0.22))
    swap_ambig_margin = float(sig_cfg.get("class_swap_ambig_veh_min_margin", 0.78))
    swap_ambig_iou = float(sig_cfg.get("class_swap_ambig_veh_min_iou", 0.65))
    swap_ambig_area = float(sig_cfg.get("class_swap_ambig_veh_min_area_px", 450.0))
    swap_known_margin = float(sig_cfg.get("class_swap_known_min_margin", 0.60))
    swap_known_iou = float(sig_cfg.get("class_swap_known_min_iou", 0.52))
    swap_known_area = float(sig_cfg.get("class_swap_known_min_area_px", 200.0))
    swap_other_margin = float(sig_cfg.get("class_swap_other_min_margin", 0.82))
    swap_other_iou = float(sig_cfg.get("class_swap_other_min_iou", 0.75))
    enabled_checks = sig_cfg.get("enabled_checks") or {}
    check_missing = bool(enabled_checks.get("MISSING_OBJECT", True))
    check_swap = bool(enabled_checks.get("CLASS_CONFUSION", True))
    check_boundary = bool(enabled_checks.get("BOUNDARY_MISMATCH", True))
    enable_ghost_alerts = enable_ghost_alerts and bool(enabled_checks.get("GHOST_BOX", True))
    g_min_px = float(sig_cfg.get("guideline_min_box_px", 0.0))
    g_min_px_by_cls = {str(k): float(v) for k, v in (sig_cfg.get("guideline_min_box_px_by_class") or {}).items()}
    swap_other_area = float(sig_cfg.get("class_swap_other_min_area_px", 500.0))
    swap_big_full_area = float(sig_cfg.get("class_swap_big_full_rescue_area_px", 8000.0))
    swap_big_full_conf = float(sig_cfg.get("class_swap_big_full_rescue_conf", 0.85))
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
                    cls_bonus = 0.15 if ann.category == pred.category else (
                        0.06 if (ann.category, pred.category) in confusion_set else 0.0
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
    frame_has_sahi = any(p.source == "sahi" for p in frame.predictions)
    for j, pred in enumerate(merged_preds):
        if j in matched_pred_indices:
            continue
        # Suppress unlabeled tiny horizon objects outside typical class-group annotation floor
        pred_w = max(0.0, pred.bbox[2] - pred.bbox[0])
        pred_h = max(0.0, pred.bbox[3] - pred.bbox[1])
        pred_area = pred_w * pred_h
        if pred.category in missing_min_area_by_class:
            min_area_req = missing_min_area_by_class[pred.category] * res_scale
        elif pred.category in {"car", "truck", "bus", "train"}:
            min_area_req = min_missing_area_vehicle * res_scale
        else:
            min_area_req = min_missing_area_small * res_scale
        req_px = g_min_px_by_cls.get(pred.category, g_min_px)
        if req_px > 0.0:
            min_area_req = max(min_area_req, (req_px * req_px) * res_scale)
        if pred_area < min_area_req:
            continue
        # Suppress overlapping or nested sub-part predictions inside an already labeled human box
        max_ov = max((compute_iou(pred.bbox, a.bbox) for a in anns), default=0.0)
        if max_ov >= 0.32:
            continue
        max_ioa_in = max(
            (intersection_area(pred.bbox, a.bbox) / max(pred_area, 1.0) for a in anns),
            default=0.0,
        )
        if max_ioa_in >= 0.58:
            continue

        is_dual = pred.has_full and pred.has_sahi
        if missing_require_dual and frame_has_sahi:
            if is_dual:
                eff_conf = math.sqrt(max(0.0, pred.full_conf) * max(0.0, pred.sahi_conf))
                thresh = float(sig_cfg["base_class_thresholds"].get(pred.category, 0.72))
                excess = eff_conf - thresh
                triggered = excess > 0.0
            elif pred.has_full and not pred.has_sahi:
                eff_conf = pred.confidence
                thresh = missing_big_full_conf
                excess = eff_conf - thresh
                triggered = (
                    pred_area >= missing_big_full_area * res_scale
                    and eff_conf >= missing_big_full_conf
                )
            else:
                eff_conf = pred.confidence
                thresh = missing_sahi_rescue_conf
                excess = eff_conf - thresh
                min_sahi_area = 180.0 if pred.category not in {"car", "truck", "bus", "train"} else 320.0
                triggered = (
                    pred.category not in {"traffic sign", "bus"}
                    and pred_area >= min_sahi_area * res_scale
                    and eff_conf >= missing_sahi_rescue_conf
                )
        else:
            eff_conf = pred.confidence
            thresh = _calibrated_threshold(pred, frame, config)
            if pred.category == "car" and not is_dual:
                thresh = min(0.92, thresh + single_source_car_shift)
            excess = eff_conf - thresh
            triggered = excess > 0.02

        if triggered and check_missing:
            missing_count += 1
            if pred.has_sahi:
                sahi_missing_count += 1
            safety_w = float(safety_map.get(pred.category, 1.0))
            ego_close_boost = 1.25 if (pred.category in VULNERABLE_ROAD_USERS and pred.bbox[3] > 460) else 1.0
            contrib = (16.0 + 52.0 * max(0.02, excess)) * safety_w * ego_close_boost
            missing_risk_sum += contrib
            missing_max_excess = max(missing_max_excess, max(0.02, excess))
            max_safety_weighted_issue = max(max_safety_weighted_issue, contrib)

            src_tag = "SAHI cắt lát vật thể nhỏ" if (pred.has_sahi and not pred.has_full) else (
                "Đồng thuận Full+SAHI" if is_dual else "Model hiệu chuẩn"
            )
            sev = "CRITICAL" if (pred.category in VULNERABLE_ROAD_USERS or contrib >= 34.0) else "HIGH"
            cx = int(0.5 * (pred.bbox[0] + pred.bbox[2]))
            cy = int(0.5 * (pred.bbox[1] + pred.bbox[3]))
            pos_vi = "bên trái" if cx < 425 else ("giữa đường" if cx < 855 else "bên phải")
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
                        f"{src_tag} tự tin {eff_conf * 100:.0f}%)"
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

        # 2a. Dual-Scale, Same-Class-Veto & Pair-Calibrated Class Confusion
        if check_swap and ann.category != pred.category and iou >= 0.46:
            pair = (ann.category, pred.category)
            is_ambig = pair in ambiguous_heavy_vehicles
            is_known_pair = pair in confusion_set

            if is_ambig:
                req_iou = swap_ambig_iou
                req_margin = swap_ambig_margin
                min_cls_area = swap_ambig_area * res_scale
            elif is_known_pair:
                req_iou = swap_known_iou
                req_margin = swap_known_margin
                min_cls_area = swap_known_area * res_scale
            else:
                req_iou = swap_other_iou
                req_margin = swap_other_margin
                min_cls_area = swap_other_area * res_scale

            req_px = g_min_px_by_cls.get(ann.category, g_min_px)
            if req_px > 0.0:
                min_cls_area = max(min_cls_area, (req_px * req_px) * res_scale)

            neighbor_same = any(
                k != ann_idx
                and anns[k].category == pred.category
                and compute_iou(anns[k].bbox, pred.bbox) >= 0.28
                for k in range(n_anns)
            )
            same_cls_conf = max(
                (
                    mp.confidence
                    for mp in merged_preds
                    if mp.category == ann.category and compute_iou(ann.bbox, mp.bbox) >= 0.45
                ),
                default=0.0,
            )
            is_dual = pred.has_full and pred.has_sahi
            if swap_require_dual and frame_has_sahi:
                if is_dual:
                    eff_pred_conf = math.sqrt(max(0.0, pred.full_conf) * max(0.0, pred.sahi_conf))
                    source_ok = True
                elif pred.has_full:
                    eff_pred_conf = pred.full_conf
                    source_ok = (
                        ann.area >= swap_big_full_area * res_scale
                        and eff_pred_conf >= swap_big_full_conf
                    )
                else:
                    eff_pred_conf = pred.sahi_conf
                    source_ok = (
                        is_known_pair
                        and ann.area >= min_cls_area
                        and eff_pred_conf >= 0.70
                    )
            else:
                eff_pred_conf = float(pred.class_probs.get(pred.category, pred.confidence))
                source_ok = True

            if (
                source_ok
                and iou >= req_iou
                and ann.area >= min_cls_area
                and not neighbor_same
                and same_cls_conf < swap_same_veto
            ):
                p_human = max(float(pred.class_probs.get(ann.category, 0.0)), 0.85 * same_cls_conf)
                margin = max(0.0, eff_pred_conf - p_human)
                if margin >= req_margin:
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
                                f"'{pred.category}' (Margin = {margin:.2f}, IoU = {iou:.2f})"
                            ),
                        )
                    )

        # 2b. Poor Boundary Localization (Universal Multi-Edge Symmetric + Unoccluded Severe Shift)
        if check_boundary and ann.category == pred.category:
            good_iou = per_class_good_iou.get(ann.category, good_iou_default)
            pred_area = max(1.0, (pred.bbox[2] - pred.bbox[0]) * (pred.bbox[3] - pred.bbox[1]))
            max_pair_area = max(ann.area, pred_area)
            req_px = g_min_px_by_cls.get(ann.category, g_min_px)
            min_bnd_area = max(250.0, (req_px * req_px) if req_px > 0.0 else 0.0) * res_scale
            em = compute_boundary_edge_metrics(ann.bbox, pred.bbox)
            mean_edge_px = em["edge_px_mean"]
            max_edge_px = em["edge_px_max"]
            gap = max(0.0, good_iou - iou)

            is_symmetric_mismatch = (
                iou < min(boundary_sym_max_iou, good_iou)
                and em["sym4"] >= boundary_sym4_min
                and em["edge_px_2nd"] >= boundary_min_edge_px_2nd * px_scale
                and max_pair_area >= min_bnd_area
                and pred.confidence >= boundary_sym_min_conf
            )
            is_unoccluded_severe_shift = (
                not ann.occluded
                and not ann.truncated
                and max_pair_area >= 600.0 * res_scale
                and iou < min(boundary_shift_max_iou, good_iou)
                and pred.confidence >= boundary_shift_min_conf
                and mean_edge_px >= 6.0 * px_scale
                and max_edge_px >= 10.0 * px_scale
                and gap >= 0.08
            )
            if is_symmetric_mismatch or is_unoccluded_severe_shift:
                boundary_bad_count += 1
                boundary_min_iou = min(boundary_min_iou, iou)
                contrib = (10.0 + 48.0 * max(gap, em["sym4"])) * (0.85 + 0.15 * safety_w)
                boundary_gap_sum += contrib
                max_safety_weighted_issue = max(max_safety_weighted_issue, contrib)

                area_ratio = (ann.width * ann.height) / pred_area
                shape_desc = "vẽ quá rộng (loose box)" if area_ratio > 1.22 else (
                    "cắt quá hẹp (tight box)" if area_ratio < 0.80 else "lệch tâm viền"
                )
                reasons.append(
                    SuspectRegion(
                        issue_type="BOUNDARY_MISMATCH",
                        severity="HIGH" if iou < 0.45 or em["sym4"] >= 0.14 else "MEDIUM",
                        risk_contribution=round(contrib, 2),
                        bbox_hint=ann.bbox,
                        annotation_id=ann.ann_id,
                        target_class=ann.category,
                        pattern_key=f"BOUNDARY_MISMATCH:{ann.category}",
                        message_vi=(
                            f"Box #{ann.ann_id} ('{ann.category}') nghi {shape_desc} "
                            f"(IoU={iou:.2f}, lệch 4 cạnh={em['sym4']*100:.0f}%)"
                        ),
                    )
                )

    # 3. Inspect unmatched human boxes -> Suspected GHOST_BOX (only in detector high-recall regime)
    is_low_vis_scene = frame.scene_attrs.timeofday == "night" or frame.scene_attrs.weather in {"rainy", "foggy", "snowy"}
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
        if max_any_iou < 0.06 and len(frame.predictions) >= 2:
            ghost_box_count += 1
            if enable_ghost_alerts:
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
