"""Consensus- & Containment-Calibrated Confident Learning (CCCL / ObjectLab) Signals."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.config import BDD100K_CLASSES, VEHICLE_GROUP, VULNERABLE_ROAD_USERS
from src.schemas import FrameRecord, ModelPrediction, SuspectRegion
from src.signals.domain_adaptation import resolve_cleanlab_threshold
from src.signals.geometry_rules import box_area, compute_ioa, compute_iou, intersection_area


@dataclass
class ConsensusPrediction:
    """Deduplicated prediction carrying cross-model / TTA vote metadata."""

    category: str
    bbox: list[float]
    confidence: float
    class_probs: dict[str, float]
    votes: float
    vote_ratio: float
    has_yolo: bool
    dual_scale: bool


def consolidate_predictions(predictions: list[ModelPrediction]) -> list[ConsensusPrediction]:
    """Merge overlapping same-class predictions and extract CCCL consensus metadata."""
    if not predictions:
        return []

    items: list[dict[str, Any]] = []
    for pred in sorted(predictions, key=lambda p: p.confidence, reverse=True):
        probs = pred.class_probs or {}
        votes = float(probs.get("__votes__", 1.0))
        vote_ratio = float(probs.get("__vote_ratio__", 0.75))
        has_yolo = float(probs.get("__has_yolo__", 1.0)) > 0.5
        dual_scale = float(probs.get("__dual_scale__", 0.0)) > 0.5
        has_full = pred.source == "full"
        has_sahi = pred.source == "sahi"

        matched = None
        for cur in items:
            if cur["category"] == pred.category and compute_iou(cur["bbox"], pred.bbox) >= 0.52:
                matched = cur
                break

        if matched is None:
            clean_probs = {k: float(v) for k, v in probs.items() if not str(k).startswith("__")}
            items.append(
                {
                    "category": pred.category,
                    "bbox": list(pred.bbox),
                    "confidence": float(pred.confidence),
                    "probs": clean_probs,
                    "votes": votes,
                    "vote_ratio": vote_ratio,
                    "has_yolo": has_yolo,
                    "dual_scale": dual_scale,
                    "has_full": has_full,
                    "has_sahi": has_sahi,
                }
            )
        else:
            w1 = matched["confidence"]
            w2 = float(pred.confidence)
            matched["bbox"] = [(matched["bbox"][i] * w1 + pred.bbox[i] * w2) / max(1e-9, w1 + w2) for i in range(4)]
            matched["confidence"] = max(matched["confidence"], float(pred.confidence))
            matched["votes"] = max(matched["votes"], votes)
            matched["vote_ratio"] = max(matched["vote_ratio"], vote_ratio)
            matched["has_yolo"] = matched["has_yolo"] or has_yolo
            matched["has_full"] = matched["has_full"] or has_full
            matched["has_sahi"] = matched["has_sahi"] or has_sahi
            matched["dual_scale"] = matched["dual_scale"] or dual_scale or (matched["has_full"] and matched["has_sahi"])

    return [
        ConsensusPrediction(
            category=it["category"],
            bbox=it["bbox"],
            confidence=it["confidence"],
            class_probs=it["probs"],
            votes=it["votes"],
            vote_ratio=it["vote_ratio"],
            has_yolo=it["has_yolo"],
            dual_scale=it["dual_scale"],
        )
        for it in items
    ]


def estimate_cleanlab_class_thresholds(
    frames: list[FrameRecord],
    config: dict[str, Any],
) -> dict[str, float]:
    """Estimate Cleanlab self-confidence thresholds t_c = E[p_hat(y=c) | y_tilde=c] across a batch."""
    base_cfg = config.get("signals", {}).get("base_class_thresholds", {})
    confs_by_class: dict[str, list[float]] = defaultdict(list)

    for frame in frames:
        if not frame.annotations or not frame.predictions:
            continue
        preds = consolidate_predictions(frame.predictions)
        for ann in frame.annotations:
            best_conf = 0.0
            for p in preds:
                if p.category == ann.category and p.confidence > best_conf and compute_iou(ann.bbox, p.bbox) >= 0.55:
                    best_conf = p.confidence
            if best_conf > 0.0:
                confs_by_class[ann.category].append(best_conf)

    thresholds: dict[str, float] = {}
    all_cats = set(BDD100K_CLASSES) | set(confs_by_class.keys()) | set(base_cfg.keys())
    for cat in all_cats:
        vals = confs_by_class.get(cat, [])
        t_val = float(np.mean(vals)) if len(vals) >= 5 else 0.85 * float(base_cfg.get(cat, 0.58))
        thresholds[cat] = float(np.clip(t_val, 0.42, 0.78))
    return thresholds


def evaluate_cccl_frame(
    frame: FrameRecord,
    config: dict[str, Any],
    class_thresholds: dict[str, Any] | None = None,
) -> tuple[dict[str, float], list[SuspectRegion]]:
    """Compute continuous CCCL features and high-precision Vietnamese SuspectRegions for one frame."""
    bdd_cfg = config.get("bdd100k", {})
    sig_cfg = config.get("signals", {})
    safety_map: dict[str, float] = bdd_cfg.get("safety_weights", {})
    per_class_good_iou: dict[str, float] = {
        str(k): float(v) for k, v in (sig_cfg.get("per_class_good_boundary_iou") or {}).items()
    }
    good_iou_default = float(sig_cfg.get("good_boundary_iou", 0.58))

    confusion_set: set[tuple[str, str]] = set()
    for a, b in bdd_cfg.get("confusion_pairs", []):
        confusion_set.add((str(a), str(b)))
        confusion_set.add((str(b), str(a)))

    if class_thresholds is None:
        base_cfg = sig_cfg.get("base_class_thresholds", {})
        class_thresholds = {c: float(np.clip(0.85 * float(base_cfg.get(c, 0.58)), 0.42, 0.78)) for c in BDD100K_CLASSES}

    anns = frame.annotations
    preds = consolidate_predictions(frame.predictions)
    n_anns, n_preds = len(anns), len(preds)

    matched_anns: set[int] = set()
    matched_preds: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    if n_anns > 0 and n_preds > 0:
        cost = np.full((n_anns, n_preds), 10.0, dtype=np.float64)
        iou_mat = np.zeros((n_anns, n_preds), dtype=np.float64)
        for i, ann in enumerate(anns):
            for j, pred in enumerate(preds):
                iou = compute_iou(ann.bbox, pred.bbox)
                iou_mat[i, j] = iou
                if iou >= 0.28:
                    ioa = compute_ioa(ann.bbox, pred.bbox)
                    cls_bonus = (
                        0.18
                        if ann.category == pred.category
                        else (0.08 if (ann.category, pred.category) in confusion_set else 0.0)
                    )
                    cost[i, j] = -(0.80 * iou + 0.20 * ioa + cls_bonus + 0.05 * pred.vote_ratio)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= 0.30:
                matched_anns.add(int(r))
                matched_preds.add(int(c))
                matches.append((int(r), int(c), float(iou_mat[r, c])))

        # Stage-2 same-class sloppy-box recovery: pair severely shifted/shrunk/expanded boxes
        # (0.12 <= IoU < 0.30 or nested IoA >= 0.80) so they become BOUNDARY_MISMATCH
        # instead of splitting into 1 false MISSING_OBJECT + 1 false GHOST_BOX.
        unmatched_r = [i for i in range(n_anns) if i not in matched_anns]
        unmatched_c = [j for j in range(n_preds) if j not in matched_preds]
        if unmatched_r and unmatched_c:
            s2_candidates: list[tuple[float, int, int, float]] = []
            for r in unmatched_r:
                ann_r = anns[r]
                for c in unmatched_c:
                    pred_c = preds[c]
                    if ann_r.category != pred_c.category:
                        continue
                    iou_rc = float(iou_mat[r, c])
                    ioa_rc = compute_ioa(ann_r.bbox, pred_c.bbox) if iou_rc > 0.0 else 0.0
                    if iou_rc >= 0.12 or (iou_rc >= 0.05 and ioa_rc >= 0.80):
                        # Ensure pred_c doesn't heavily overlap an already matched annotation
                        other_ov = max(
                            (float(iou_mat[k, c]) for k in matched_anns),
                            default=0.0,
                        )
                        if other_ov < 0.30:
                            s2_candidates.append((iou_rc + 0.35 * ioa_rc, r, c, iou_rc))
            s2_candidates.sort(reverse=True)
            for _, r, c, iou_rc in s2_candidates:
                if r in matched_anns or c in matched_preds:
                    continue
                matched_anns.add(r)
                matched_preds.add(c)
                matches.append((r, c, iou_rc))

    reasons: list[SuspectRegion] = []
    fw = float(max(frame.width, 1))
    fh = float(max(frame.height, 1))
    res_scale = (fw * fh) / (1280.0 * 720.0)
    px_scale = min(fw / 1280.0, fh / 720.0)

    # 1. Overlooked / Missing Object Scoring with Containment Suppression & Consensus Weighting
    overlooked_scores: list[float] = []
    overlooked_safety_scores: list[float] = []
    overlooked_actionable_cnt = 0

    tight_matched_anns = {r for r, _, m_iou in matches if m_iou >= 0.65}
    is_night_frame = frame.scene_attrs.timeofday == "night"
    is_adv_weather = frame.scene_attrs.weather in {"rainy", "foggy", "snowy"}
    env_tc_shift = (0.06 if is_night_frame else 0.0) + (0.04 if is_adv_weather else 0.0)

    for j, pred in enumerate(preds):
        if j in matched_preds:
            continue
        ba = box_area(pred.bbox)
        if ba < 90.0 * res_scale:
            continue
        strong_consensus = pred.votes >= 2.0 and pred.confidence >= 0.72
        # Suppress overlap with unmatched human boxes (>=0.30), or tightly matched neighbors (>=0.50 if strong consensus)
        blocked_by_iou = False
        for a_idx, a in enumerate(anns):
            ov_iou = compute_iou(pred.bbox, a.bbox)
            iou_cap = 0.50 if (strong_consensus and a_idx in tight_matched_anns) else 0.30
            if ov_iou >= iou_cap:
                blocked_by_iou = True
                break
        if blocked_by_iou:
            continue

        # Suppress sub-part hallucinations inside same-class/vehicle-group boxes (>=0.58), while allowing foreground VRUs (<0.88)
        pred_is_veh = pred.category in VEHICLE_GROUP
        blocked_by_ioa = False
        for a in anns:
            ioa_in = intersection_area(pred.bbox, a.bbox) / max(ba, 1.0)
            same_grp = (a.category == pred.category) or (pred_is_veh and a.category in VEHICLE_GROUP)
            if ioa_in >= (0.58 if same_grp else 0.88):
                blocked_by_ioa = True
                break
        if blocked_by_ioa:
            continue

        # Suppress partial horizon / ego-hood border artifacts unless multi-model high confidence
        touches_extreme_border = (
            pred.bbox[0] <= 8.0 * px_scale
            or pred.bbox[1] <= 12.0 * px_scale
            or pred.bbox[2] >= fw - 8.0 * px_scale
            or pred.bbox[3] >= fh - 18.0 * px_scale
        )
        if touches_extreme_border and (pred.votes < 2.0 or pred.confidence < 0.78):
            continue

        base_tc = resolve_cleanlab_threshold(class_thresholds, frame, pred.category, default=0.58)
        is_domain_stratified = isinstance(class_thresholds, dict) and "__global__" in class_thresholds
        eff_shift = (env_tc_shift * 0.35) if is_domain_stratified else env_tc_shift
        tc = min(0.84, base_tc + (eff_shift * 0.5 if pred.dual_scale else eff_shift))
        consensus_factor = (
            (0.55 + 0.45 * pred.vote_ratio) * (1.0 if pred.has_yolo else 0.45) * (1.08 if pred.dual_scale else 1.0)
        )
        is_small_sign_or_light = pred.category in {"traffic sign", "traffic light"}
        tc_mult = 0.86 if is_small_sign_or_light else 0.62
        score = max(0.0, (pred.confidence - tc_mult * tc) / max(0.20, 1.0 - tc_mult * tc)) * consensus_factor
        sw = float(safety_map.get(pred.category, 1.0))
        if is_small_sign_or_light and ba < 950.0 * res_scale:
            sw = min(sw, 0.95)
            if pred.confidence < max(0.76, tc + 0.06):
                score *= 0.45
        overlooked_scores.append(score)
        overlooked_safety_scores.append(score * sw)

        min_area = (330.0 if pred.category in VEHICLE_GROUP else 145.0) * res_scale
        req_votes_ok = pred.votes >= 2.0 or (pred.has_yolo and pred.confidence >= min(0.88, tc + 0.10))
        if score >= 0.35:
            overlooked_actionable_cnt += 1
        if score >= 0.43 and ba >= min_area and req_votes_ok:
            contrib = min(55.0, (14.0 + 38.0 * score) * sw)
            sev = "CRITICAL" if (pred.category in VULNERABLE_ROAD_USERS or contrib >= 34.0) else "HIGH"
            cx = int(0.5 * (pred.bbox[0] + pred.bbox[2]))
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
                        f"[CCCL] Nghi bỏ sót '{pred.category}' ở vùng {pos_vi} "
                        f"(đồng thuận {pred.vote_ratio * 100:.0f}%, conf={pred.confidence:.2f} vs t_c={tc:.2f})"
                    ),
                    message_en=(
                        f"[CCCL] Possible missing '{pred.category}' {pos_en} "
                        f"(consensus {pred.vote_ratio * 100:.0f}%, conf={pred.confidence:.2f} vs t_c={tc:.2f})"
                    ),
                )
            )

    # 2. Class-Swap (Neighbor-Aware Cleanlab Margin) & Scale/Pixel-Calibrated Containment Gap
    swap_scores: list[float] = []
    contain_gaps: list[float] = []
    boundary_ious: list[float] = []
    contain_gap_cnt = 0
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

    for ann_idx, pred_idx, iou in matches:
        ann = anns[ann_idx]
        pred = preds[pred_idx]
        sw = max(float(safety_map.get(ann.category, 1.0)), float(safety_map.get(pred.category, 1.0)))

        if ann.category != pred.category and iou >= 0.46:
            pair = (ann.category, pred.category)
            neighbor_same = any(
                k != ann_idx and anns[k].category == pred.category and compute_iou(anns[k].bbox, pred.bbox) >= 0.28
                for k in range(n_anns)
            )
            if not neighbor_same:
                p_top = float(pred.class_probs.get(pred.category, pred.confidence))
                p_hum = float(pred.class_probs.get(ann.category, 0.05))
                margin = max(0.0, p_top - p_hum)
                is_known = pair in confusion_set
                is_ambig_heavy = pair in ambiguous_heavy_vehicles
                pair_w = 0.95 if is_ambig_heavy else (1.25 if is_known else 0.85)
                heavy_damp = 0.42 if (is_ambig_heavy and (p_top < 0.79 or margin < 0.54)) else 1.0
                s_val = margin * pred.vote_ratio * pair_w * sw * heavy_damp
                swap_scores.append(s_val)

                min_cls_area = (260.0 if pair in small_overhead_pair else 160.0) * res_scale
                if is_ambig_heavy:
                    req_margin = 0.54 if pred.votes >= 2.0 else 0.64
                else:
                    req_margin = 0.30 if (is_known and pred.votes >= 2.0) else (0.44 if pred.votes >= 2.0 else 0.58)
                if (ann.occluded or ann.truncated) and ann.area < 900.0 * res_scale:
                    req_margin += 0.08
                max_p_hum = 0.18 if is_ambig_heavy else 0.25

                if ann.area >= min_cls_area and margin >= req_margin and p_hum < max_p_hum:
                    contrib = min(50.0, (16.0 + 32.0 * margin) * sw * (1.15 if pred.votes >= 2.0 else 0.9))
                    reasons.append(
                        SuspectRegion(
                            issue_type="CLASS_CONFUSION",
                            severity="CRITICAL" if contrib >= 34.0 else "HIGH",
                            risk_contribution=round(contrib, 2),
                            bbox_hint=ann.bbox,
                            annotation_id=ann.ann_id,
                            target_class=pred.category,
                            pattern_key=f"CLASS_CONFUSION:{ann.category}->{pred.category}",
                            message_vi=(
                                f"[CCCL] Box #{ann.ann_id} gán '{ann.category}' nhưng nghi nhầm với "
                                f"'{pred.category}' (Cleanlab margin={margin:.2f}, đồng thuận={pred.vote_ratio * 100:.0f}%)"
                            ),
                            message_en=(
                                f"[CCCL] Box #{ann.ann_id} is labeled '{ann.category}' but looks like "
                                f"'{pred.category}' (Cleanlab margin={margin:.2f}, consensus={pred.vote_ratio * 100:.0f}%)"
                            ),
                        )
                    )

        if ann.category == pred.category and pred.confidence >= 0.52:
            ioa_max = compute_ioa(ann.bbox, pred.bbox)
            pred_area = max(1.0, box_area(pred.bbox))
            max_pair_area = max(ann.area, pred_area)
            if max_pair_area >= 320.0 * res_scale and pred.confidence >= 0.58:
                boundary_ious.append(iou)
            edge_diffs = [abs(ann.bbox[k] - pred.bbox[k]) for k in range(4)]
            mean_edge_px = 0.25 * sum(edge_diffs)
            max_edge_px = max(edge_diffs)

            # Continuous containment gap for GBDT ranker
            size_damp = min(1.0, max_pair_area / max(1.0, 420.0 * res_scale))
            occ_scale = 1.0 if (not ann.occluded and not ann.truncated) else 0.82
            c_gap = (ioa_max - iou) * occ_scale * size_damp if ioa_max >= 0.82 else 0.0
            contain_gaps.append(c_gap)
            if c_gap >= 0.30:
                contain_gap_cnt += 1

            good_iou = per_class_good_iou.get(ann.category, good_iou_default)
            area_ratio = ann.area / pred_area
            log_scale_err = abs(math.log(max(area_ratio, 1e-3)))

            # Trigger 1: Stage-2 severe localization failure (IoU < 0.30, same class)
            is_severe_stage2 = (
                iou < 0.30
                and max_pair_area >= 300.0 * res_scale
                and mean_edge_px >= 6.0 * px_scale
                and pred.confidence >= 0.56
                and (pred.votes >= 2.0 or pred.confidence >= 0.70)
            )
            # Trigger 2: Medium/large box (including occluded traffic vehicles with stricter margin)
            occ_extra = 0.04 if (ann.occluded or ann.truncated) else 0.0
            is_substantial_stage1 = (
                max_pair_area >= 480.0 * res_scale
                and mean_edge_px >= 6.5 * px_scale
                and max_edge_px >= 10.5 * px_scale
                and (pred.votes >= 2.0 or pred.confidence >= 0.75)
                and (
                    (c_gap >= (0.35 + occ_extra) and pred.confidence >= 0.64)
                    or (pred.confidence >= 0.66 and iou < (good_iou - 0.10 - occ_extra) and log_scale_err >= 0.30)
                )
            )
            if is_severe_stage2 or is_substantial_stage1:
                contrib = min(40.0, (12.0 + 36.0 * max(c_gap, good_iou - iou)) * (0.85 + 0.15 * sw))
                shape_desc = (
                    "vẽ rộng dư mép (loose)"
                    if area_ratio > 1.22
                    else ("cắt hẹp thiếu thân (tight)" if area_ratio < 0.80 else "lệch khung")
                )
                shape_en = "too loose" if area_ratio > 1.22 else ("too tight" if area_ratio < 0.80 else "shifted")
                reasons.append(
                    SuspectRegion(
                        issue_type="BOUNDARY_MISMATCH",
                        severity="HIGH" if iou < 0.45 or c_gap >= 0.40 else "MEDIUM",
                        risk_contribution=round(contrib, 2),
                        bbox_hint=ann.bbox,
                        annotation_id=ann.ann_id,
                        target_class=ann.category,
                        pattern_key=f"BOUNDARY_MISMATCH:{ann.category}",
                        message_vi=(
                            f"[CCCL] Box #{ann.ann_id} ('{ann.category}') nghi {shape_desc} "
                            f"(IoU={iou:.2f}, ContainmentGap={c_gap:.2f})"
                        ),
                        message_en=(
                            f"[CCCL] Box #{ann.ann_id} ('{ann.category}') looks {shape_en} "
                            f"(IoU={iou:.2f}, ContainmentGap={c_gap:.2f})"
                        ),
                    )
                )

    # 3. Continuous Unflagged Occlusion & Detector-Recall-Aware Ghost Box Likelihood
    unflagged_occ_cont = 0.0
    for i, a in enumerate(anns):
        if not a.occluded and a.category not in {"traffic light", "traffic sign"}:
            for j, b in enumerate(anns):
                if i != j and b.bbox[3] >= a.bbox[3] + 3.0 and compute_iou(a.bbox, b.bbox) < 0.72:
                    cov = intersection_area(a.bbox, b.bbox) / max(a.area, 1.0)
                    if cov > unflagged_occ_cont:
                        unflagged_occ_cont = cov

    ghost_scores: list[float] = []
    is_low_vis_scene = frame.scene_attrs.timeofday == "night" or frame.scene_attrs.weather in {
        "rainy",
        "foggy",
        "snowy",
    }
    for i, ann in enumerate(anns):
        if i in matched_anns or ann.occluded or ann.truncated:
            continue
        # Only accuse human of GHOST_BOX in the high-recall size regime where detectors do not miss real objects
        min_ghost_area = (4800.0 if ann.category in {"traffic sign", "traffic light"} else 2600.0) * res_scale
        if is_low_vis_scene and ann.bbox[3] >= 0.42 * fh:
            min_ghost_area = max(min_ghost_area, 4800.0 * res_scale)
        if ann.area < min_ghost_area or min(ann.width, ann.height) < 32.0 * px_scale:
            continue
        max_ov_cons = max((compute_iou(ann.bbox, p.bbox) for p in preds), default=0.0)
        max_ov_raw = max((compute_iou(ann.bbox, p.bbox) for p in frame.predictions), default=0.0)
        max_ov = max(max_ov_cons, max_ov_raw)
        if max_ov < 0.08 and len(preds) >= 2:
            sky_boost = 1.4 if ann.bbox[3] < 0.40 * fh else 1.0
            g_score = (1.0 - max_ov * 10.0) * sky_boost
            ghost_scores.append(g_score)
            if max_ov < 0.05:
                reasons.append(
                    SuspectRegion(
                        issue_type="GHOST_BOX",
                        severity="HIGH",
                        risk_contribution=round(min(30.0, 18.0 * sky_boost), 2),
                        bbox_hint=ann.bbox,
                        annotation_id=ann.ann_id,
                        target_class=ann.category,
                        pattern_key=f"GHOST_BOX:{ann.category}",
                        message_vi=(
                            f"[CCCL] Box #{ann.ann_id} ('{ann.category}') không khớp tín hiệu đồng thuận nào "
                            f"(Nghi hộp ma / bóng phản chiếu)"
                        ),
                        message_en=(
                            f"[CCCL] Box #{ann.ann_id} ('{ann.category}') matches no consensus signal "
                            f"(possible ghost box or reflection)"
                        ),
                    )
                )

    top3_ov = sorted(overlooked_scores, reverse=True)[:3]
    features = {
        "cccl_overlooked_max": float(max(overlooked_scores, default=0.0)),
        "cccl_overlooked_sum": float(sum(top3_ov)),
        "cccl_overlooked_safety_max": float(max(overlooked_safety_scores, default=0.0)),
        "cccl_overlooked_cnt": float(overlooked_actionable_cnt),
        "cccl_swap_max": float(max(swap_scores, default=0.0)),
        "cccl_swap_sum": float(sum(swap_scores)),
        "cccl_contain_gap_max": float(max(contain_gaps, default=0.0)),
        "cccl_contain_gap_cnt": float(contain_gap_cnt),
        "cccl_boundary_min_iou": float(min(boundary_ious, default=1.0)),
        "cccl_ghost_max": float(max(ghost_scores, default=0.0)),
        "cccl_unflagged_occ_cont": float(unflagged_occ_cont),
    }
    return features, reasons
