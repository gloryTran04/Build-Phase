"""Consensus- & Containment-Calibrated Confident Learning (CCCL / ObjectLab) Signals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.config import BDD100K_CLASSES, VEHICLE_GROUP, VULNERABLE_ROAD_USERS
from src.schemas import FrameRecord, ModelPrediction, SuspectRegion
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


def _consolidate_predictions(predictions: list[ModelPrediction]) -> list[ConsensusPrediction]:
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
            matched["bbox"] = [
                (matched["bbox"][i] * w1 + pred.bbox[i] * w2) / max(1e-9, w1 + w2)
                for i in range(4)
            ]
            matched["confidence"] = max(matched["confidence"], float(pred.confidence))
            matched["votes"] = max(matched["votes"], votes)
            matched["vote_ratio"] = max(matched["vote_ratio"], vote_ratio)
            matched["has_yolo"] = matched["has_yolo"] or has_yolo
            matched["has_full"] = matched["has_full"] or has_full
            matched["has_sahi"] = matched["has_sahi"] or has_sahi
            matched["dual_scale"] = matched["dual_scale"] or dual_scale or (
                matched["has_full"] and matched["has_sahi"]
            )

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
        preds = _consolidate_predictions(frame.predictions)
        for ann in frame.annotations:
            best_conf = 0.0
            for p in preds:
                if p.category == ann.category and compute_iou(ann.bbox, p.bbox) >= 0.55:
                    if p.confidence > best_conf:
                        best_conf = p.confidence
            if best_conf > 0.0:
                confs_by_class[ann.category].append(best_conf)

    thresholds: dict[str, float] = {}
    all_cats = set(BDD100K_CLASSES) | set(confs_by_class.keys()) | set(base_cfg.keys())
    for cat in all_cats:
        vals = confs_by_class.get(cat, [])
        if len(vals) >= 5:
            t_val = float(np.mean(vals))
        else:
            t_val = 0.85 * float(base_cfg.get(cat, 0.58))
        thresholds[cat] = float(np.clip(t_val, 0.42, 0.78))
    return thresholds


def evaluate_cccl_frame(
    frame: FrameRecord,
    config: dict[str, Any],
    class_thresholds: dict[str, float] | None = None,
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
        class_thresholds = {
            c: float(np.clip(0.85 * float(base_cfg.get(c, 0.58)), 0.42, 0.78))
            for c in BDD100K_CLASSES
        }

    anns = frame.annotations
    preds = _consolidate_predictions(frame.predictions)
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
                    cls_bonus = 0.18 if ann.category == pred.category else (
                        0.08 if (ann.category, pred.category) in confusion_set else 0.0
                    )
                    cost[i, j] = -(0.80 * iou + 0.20 * ioa + cls_bonus + 0.05 * pred.vote_ratio)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= 0.30:
                matched_anns.add(int(r))
                matched_preds.add(int(c))
                matches.append((int(r), int(c), float(iou_mat[r, c])))

    reasons: list[SuspectRegion] = []

    # 1. Overlooked / Missing Object Scoring with Containment Suppression & Consensus Weighting
    overlooked_scores: list[float] = []
    overlooked_safety_scores: list[float] = []
    overlooked_actionable_cnt = 0

    for j, pred in enumerate(preds):
        if j in matched_preds:
            continue
        ba = box_area(pred.bbox)
        if ba < 64.0:
            continue
        max_iou_any = max((compute_iou(pred.bbox, a.bbox) for a in anns), default=0.0)
        if max_iou_any >= 0.35:
            continue
        max_ioa_in = max(
            (intersection_area(pred.bbox, a.bbox) / max(ba, 1.0) for a in anns),
            default=0.0,
        )
        if max_ioa_in >= 0.70:
            continue

        tc = class_thresholds.get(pred.category, 0.58)
        consensus_factor = (
            (0.55 + 0.45 * pred.vote_ratio)
            * (1.0 if pred.has_yolo else 0.45)
            * (1.08 if pred.dual_scale else 1.0)
        )
        score = max(0.0, (pred.confidence - 0.55 * tc) / max(0.25, 1.0 - 0.55 * tc)) * consensus_factor
        sw = float(safety_map.get(pred.category, 1.0))
        overlooked_scores.append(score)
        overlooked_safety_scores.append(score * sw)

        min_area = 200.0 if pred.category in VEHICLE_GROUP else 90.0
        req_votes_ok = pred.votes >= 2.0 or (pred.has_yolo and pred.confidence >= min(0.86, tc + 0.08))
        if score >= 0.35:
            overlooked_actionable_cnt += 1
        if score >= 0.40 and ba >= min_area and req_votes_ok:
            contrib = min(55.0, (14.0 + 38.0 * score) * sw)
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
                        f"[CCCL] Nghi bỏ sót '{pred.category}' ở vùng {pos_vi} "
                        f"(đồng thuận {pred.vote_ratio * 100:.0f}%, conf={pred.confidence:.2f} vs t_c={tc:.2f})"
                    ),
                )
            )

    # 2. Class-Swap (Neighbor-Aware Cleanlab Margin) & Asymmetric Containment Gap
    swap_scores: list[float] = []
    contain_gaps: list[float] = []
    boundary_ious: list[float] = []
    contain_gap_cnt = 0

    for ann_idx, pred_idx, iou in matches:
        ann = anns[ann_idx]
        pred = preds[pred_idx]
        sw = max(float(safety_map.get(ann.category, 1.0)), float(safety_map.get(pred.category, 1.0)))

        if ann.category != pred.category and iou >= 0.45:
            neighbor_same = any(
                k != ann_idx
                and anns[k].category == pred.category
                and compute_iou(anns[k].bbox, pred.bbox) >= 0.30
                for k in range(n_anns)
            )
            if not neighbor_same:
                p_top = float(pred.class_probs.get(pred.category, pred.confidence))
                p_hum = float(pred.class_probs.get(ann.category, 0.05))
                margin = max(0.0, p_top - p_hum)
                is_known = (ann.category, pred.category) in confusion_set
                pair_w = 1.25 if is_known else 0.85
                s_val = margin * pred.vote_ratio * pair_w * sw
                swap_scores.append(s_val)

                req_margin = 0.28 if (is_known and pred.votes >= 2.0) else (0.42 if pred.votes >= 2.0 else 0.56)
                if margin >= req_margin and p_hum < 0.25:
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
                        )
                    )

        if ann.category == pred.category and pred.confidence >= 0.52:
            boundary_ious.append(iou)
            ioa_max = compute_ioa(ann.bbox, pred.bbox)
            occ_scale = 1.0 if (not ann.occluded and not ann.truncated) else 0.65
            c_gap = (ioa_max - iou) * occ_scale if ioa_max >= 0.84 else 0.0
            contain_gaps.append(c_gap)
            if c_gap >= 0.30:
                contain_gap_cnt += 1

            good_iou = per_class_good_iou.get(ann.category, good_iou_default)
            pred_area = max(1.0, box_area(pred.bbox))
            area_ratio = ann.area / pred_area
            log_scale_err = abs(math.log(max(area_ratio, 1e-3)))
            if (c_gap >= 0.30 and pred.confidence >= 0.58) or (
                not ann.occluded
                and not ann.truncated
                and pred.votes >= 2.0
                and pred.confidence >= 0.64
                and iou < good_iou - 0.08
                and log_scale_err >= 0.28
            ):
                contrib = min(40.0, (12.0 + 36.0 * max(c_gap, good_iou - iou)) * (0.85 + 0.15 * sw))
                shape_desc = "vẽ rộng dư mép (loose)" if area_ratio > 1.22 else (
                    "cắt hẹp thiếu thân (tight)" if area_ratio < 0.80 else "lệch khung"
                )
                reasons.append(
                    SuspectRegion(
                        issue_type="BOUNDARY_MISMATCH",
                        severity="HIGH" if iou < 0.52 or c_gap >= 0.36 else "MEDIUM",
                        risk_contribution=round(contrib, 2),
                        bbox_hint=ann.bbox,
                        annotation_id=ann.ann_id,
                        target_class=ann.category,
                        pattern_key=f"BOUNDARY_MISMATCH:{ann.category}",
                        message_vi=(
                            f"[CCCL] Box #{ann.ann_id} ('{ann.category}') nghi {shape_desc} "
                            f"(IoU={iou:.2f}, ContainmentGap={c_gap:.2f})"
                        ),
                    )
                )

    # 3. Continuous Unflagged Occlusion & Strict Ghost Box Likelihood
    unflagged_occ_cont = 0.0
    for i, a in enumerate(anns):
        if not a.occluded and a.category not in {"traffic light", "traffic sign"}:
            for j, b in enumerate(anns):
                if i != j and b.bbox[3] >= a.bbox[3] + 3.0 and compute_iou(a.bbox, b.bbox) < 0.72:
                    cov = intersection_area(a.bbox, b.bbox) / max(a.area, 1.0)
                    if cov > unflagged_occ_cont:
                        unflagged_occ_cont = cov

    ghost_scores: list[float] = []
    for i, ann in enumerate(anns):
        if i in matched_anns or ann.occluded or ann.truncated:
            continue
        if ann.area < 350.0 or min(ann.width, ann.height) < 15.0:
            continue
        max_ov = max((compute_iou(ann.bbox, p.bbox) for p in preds), default=0.0)
        if max_ov < 0.08 and len(preds) >= 2:
            sky_boost = 1.4 if ann.bbox[3] < 0.40 * max(frame.height, 1) else 1.0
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
