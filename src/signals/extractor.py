"""Batch feature & suspect region orchestrator across all SpotlightQC signal streams + CCCL."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.config import VULNERABLE_ROAD_USERS
from src.guideline.profile import GuidelineProfile, apply_guideline_to_config, guideline_from_config
from src.schemas import FrameRecord, SuspectRegion
from src.signals.cccl_confident_learning import (
    _consolidate_predictions,
    estimate_cleanlab_class_thresholds,
    evaluate_cccl_frame,
)
from src.signals.geometry_rules import (
    box_area,
    build_batch_geometry_stats,
    compute_ioa,
    compute_iou,
    evaluate_geometry_and_attribute_rules,
    intersection_area,
)
from src.signals.model_disagreement import (
    _merge_full_and_sahi_predictions,
    compute_boundary_edge_metrics,
    evaluate_model_disagreement,
)
from src.signals.sam_refiner import refine_batch_geometry_with_sam
from src.signals.scene_and_telemetry import evaluate_scene_and_telemetry


def _extract_continuous_vision_features(
    frame: FrameRecord,
    total_suspect_regions: float,
    raw_issue_sum: float,
) -> dict[str, float]:
    """Extract 25 continuous vision/density/IoU/disagreement features for the Tier-2 Meta-Ranker."""
    anns = frame.annotations
    cpreds = _consolidate_predictions(frame.predictions)
    n_a = len(anns)
    n_p = len(cpreds)

    matched_a: set[int] = set()
    matched_p: set[int] = set()
    matched_ious: list[float] = []
    disagree_confs: list[float] = []
    contain_gaps_raw: list[float] = []

    if n_a > 0 and n_p > 0:
        cost = np.full((n_a, n_p), 10.0, dtype=np.float64)
        iou_m = np.zeros((n_a, n_p), dtype=np.float64)
        for i, a in enumerate(anns):
            for j, p in enumerate(cpreds):
                iou = compute_iou(a.bbox, p.bbox)
                iou_m[i, j] = iou
                if iou >= 0.25:
                    cb = 0.15 if a.category == p.category else 0.0
                    cost[i, j] = -(iou + cb)
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if iou_m[r, c] >= 0.28:
                matched_a.add(int(r))
                matched_p.add(int(c))
                iou = float(iou_m[r, c])
                matched_ious.append(iou)
                a, p = anns[r], cpreds[c]
                if a.category != p.category:
                    disagree_confs.append(float(p.confidence * p.vote_ratio))
                else:
                    ioa = compute_ioa(a.bbox, p.bbox)
                    contain_gaps_raw.append(max(0.0, ioa - iou))

    unm_pred_scores: list[float] = []
    unm_pred_votes2 = 0
    for j, p in enumerate(cpreds):
        if j in matched_p:
            continue
        ba = box_area(p.bbox)
        max_ioa_in = max((intersection_area(p.bbox, a.bbox) / max(ba, 1.0) for a in anns), default=0.0)
        if max_ioa_in < 0.65:
            sc = float(p.confidence * (0.5 + 0.5 * p.vote_ratio))
            unm_pred_scores.append(sc)
            if p.votes >= 2.0 and p.confidence >= 0.55:
                unm_pred_votes2 += 1

    unm_ann_areas: list[float] = []
    unm_ann_sky_areas: list[float] = []
    for i, a in enumerate(anns):
        if i in matched_a:
            continue
        max_ov = max((compute_iou(a.bbox, p.bbox) for p in frame.predictions), default=0.0)
        if max_ov < 0.08:
            unm_ann_areas.append(a.area)
            if a.bbox[3] < 0.45 * max(frame.height, 1):
                unm_ann_sky_areas.append(a.area)

    max_dup_iou = 0.0
    max_dup_ioa = 0.0
    occ_covs: list[float] = []
    for i, a in enumerate(anns):
        best_occ = 0.0
        for j, b in enumerate(anns):
            if i == j:
                continue
            iou = compute_iou(a.bbox, b.bbox)
            if j > i and a.category == b.category:
                if iou > max_dup_iou:
                    max_dup_iou = iou
                ioa = compute_ioa(a.bbox, b.bbox)
                if iou >= 0.45 and ioa > max_dup_ioa:
                    max_dup_ioa = ioa
            if not a.occluded and b.bbox[3] >= a.bbox[3] + 3.0 and iou < 0.72:
                cov = intersection_area(a.bbox, b.bbox) / max(1.0, a.area)
                if cov > best_occ:
                    best_occ = cov
        if best_occ > 0.15:
            occ_covs.append(best_occ)

    # Domain-invariant Round 2-4 features: Swap margin, Boundary gap, Ghost, Dual-scale SAHI, 2-to-1 dup
    fh = float(max(frame.height, 1))
    fw = float(max(frame.width, 1))
    img_area = max(1.0, fw * fh)
    mx_full_sw = 0.0
    mx_dual_sw = 0.0
    cnt_sw = 0
    min_full_iou = 1.0
    max_area_gap = 0.0
    bnd_sub072_cnt = 0
    bnd_w_gap = 0.0
    ghost_upper_cnt = 0
    ghost_clear_max_area = 0.0
    pred_claim = [0] * len(frame.predictions)

    for a in anns:
        diff_full, diff_sahi, same_max = 0.0, 0.0, 0.0
        bf_iou, bf_conf, bf_area = 0.0, 0.0, 0.0
        ba_iou, ba_conf, ba_area = 0.0, 0.0, 0.0
        best_any_iou = 0.0
        best_p_j, best_p_same_ov = -1, 0.0

        for j, p in enumerate(frame.predictions):
            ov = compute_iou(a.bbox, p.bbox)
            if ov > best_any_iou:
                best_any_iou = ov
            if p.category == a.category:
                if ov > best_p_same_ov:
                    best_p_same_ov, best_p_j = ov, j
                if ov > ba_iou:
                    ba_iou, ba_conf, ba_area = ov, p.confidence, p.area
                if p.source == "full" and ov > bf_iou:
                    bf_iou, bf_conf, bf_area = ov, p.confidence, p.area
                if ov >= 0.48:
                    same_max = max(same_max, p.confidence)
            elif ov >= 0.48:
                if p.source == "full" and p.confidence > diff_full:
                    diff_full = p.confidence
                elif p.source == "sahi" and p.confidence > diff_sahi:
                    diff_sahi = p.confidence

        if best_p_j >= 0 and best_p_same_ov >= 0.45:
            pred_claim[best_p_j] += 1

        best_d = max(diff_full, diff_sahi)
        dual_sw = diff_full >= 0.30 and diff_sahi >= 0.30
        sw_sc = best_d * (1.2 if dual_sw else 1.0) - 0.60 * same_max
        if sw_sc > 0.20:
            cnt_sw += 1
            mx_full_sw = max(mx_full_sw, max(0.0, diff_full - 0.60 * same_max))
            if dual_sw:
                mx_dual_sw = max(mx_dual_sw, sw_sc)

        use_iou = bf_iou if bf_iou >= 0.15 else ba_iou
        use_conf = bf_conf if bf_iou >= 0.15 else ba_conf
        use_area = bf_area if bf_iou >= 0.15 else ba_area
        if use_iou >= 0.15 and use_conf >= 0.40:
            min_full_iou = min(min_full_iou, use_iou)
            if use_area > 1.0 and a.area > 1.0:
                max_area_gap = max(max_area_gap, abs(math.log(a.area / use_area)) * use_conf)
            if use_iou < 0.72:
                bnd_sub072_cnt += 1
                bnd_w_gap += (0.75 - use_iou) * use_conf

        if best_any_iou < 0.12 and not a.occluded and not a.truncated:
            norm_a = a.area / img_area
            ghost_clear_max_area = max(ghost_clear_max_area, norm_a)
            if a.bbox[3] <= 0.48 * fh and norm_a <= 0.003:
                ghost_upper_cnt += 1

    dual_miss_max = 0.0
    dual_miss_sum = 0.0
    for j, p in enumerate(cpreds):
        if j in matched_p or not p.dual_scale:
            continue
        if max((compute_iou(p.bbox, a.bbox) for a in anns), default=0.0) < 0.30:
            dual_miss_max = max(dual_miss_max, float(p.confidence))
            dual_miss_sum += float(p.confidence)

    merged_preds = _merge_full_and_sahi_predictions(frame.predictions)
    bnd_sym3_max = 0.0
    bnd_sym4_max = 0.0
    bnd_sym3_w_max = 0.0
    bnd_sym4_w_max = 0.0
    bnd_sym3_cnt = 0
    bnd_clean_min_iou = 1.0
    bnd_clean_log_scale_max = 0.0
    bnd_edge2nd_w_max = 0.0
    bnd_cgap_sym_max = 0.0

    for a in anns:
        best_mp = None
        best_miou = 0.0
        for mp in merged_preds:
            if mp.category == a.category:
                ov = compute_iou(a.bbox, mp.bbox)
                if ov > best_miou:
                    best_miou = ov
                    best_mp = mp
        if best_mp is None or best_miou < 0.15 or best_mp.confidence < 0.40:
            continue
        em = compute_boundary_edge_metrics(a.bbox, best_mp.bbox)
        conf_m = float(best_mp.confidence)
        dual_m = bool(best_mp.has_full and best_mp.has_sahi)
        max_pair_a = float(
            max(a.area, (best_mp.bbox[2] - best_mp.bbox[0]) * (best_mp.bbox[3] - best_mp.bbox[1]))
        )
        w_conf = conf_m * (1.12 if dual_m else 1.0) * min(1.0, max_pair_a / 400.0)
        bnd_sym3_max = max(bnd_sym3_max, em["sym3"])
        bnd_sym4_max = max(bnd_sym4_max, em["sym4"])
        bnd_sym3_w_max = max(bnd_sym3_w_max, em["sym3"] * w_conf)
        bnd_sym4_w_max = max(bnd_sym4_w_max, em["sym4"] * w_conf)
        bnd_edge2nd_w_max = max(bnd_edge2nd_w_max, em["edge_abs_2nd"] * w_conf)
        bnd_cgap_sym_max = max(bnd_cgap_sym_max, em["c_gap"] * (0.3 + 2.0 * em["sym3"]) * w_conf)
        if em["sym3"] >= 0.08 and conf_m >= 0.50:
            bnd_sym3_cnt += 1
        if (not a.occluded and not a.truncated) and conf_m >= 0.55 and max_pair_a >= 400.0:
            bnd_clean_min_iou = min(bnd_clean_min_iou, em["iou"])
            bnd_clean_log_scale_max = max(bnd_clean_log_scale_max, em["log_scale"] * conf_m)

    veh_set = {"car", "truck", "bus", "train"}
    miss_geo_dual_max = 0.0
    miss_geo_dual_sum = 0.0
    miss_veh_dual_max = 0.0
    miss_area_w_max = 0.0
    for mp in merged_preds:
        pa = max(1.0, (mp.bbox[2] - mp.bbox[0]) * (mp.bbox[3] - mp.bbox[1]))
        if pa < 120.0:
            continue
        if max((compute_iou(mp.bbox, a.bbox) for a in anns), default=0.0) >= 0.30:
            continue
        if max((intersection_area(mp.bbox, a.bbox) / pa for a in anns), default=0.0) >= 0.55:
            continue
        is_dual = mp.has_full and mp.has_sahi
        geo_dc = math.sqrt(max(0.0, mp.full_conf) * max(0.0, mp.sahi_conf)) if is_dual else 0.0
        area_w = min(1.0, math.log1p(pa / 150.0) / math.log1p(25.0))
        eff_c = geo_dc if is_dual else (mp.full_conf * (0.95 if pa >= 10000.0 else 0.72))
        miss_geo_dual_max = max(miss_geo_dual_max, geo_dc)
        if geo_dc >= 0.55:
            miss_geo_dual_sum += geo_dc - 0.50
        if mp.category in veh_set and pa >= 450.0:
            miss_veh_dual_max = max(miss_veh_dual_max, geo_dc)
        miss_area_w_max = max(miss_area_w_max, eff_c * area_w)

    ambig_veh_pairs = {
        ("truck", "car"), ("car", "truck"),
        ("bus", "truck"), ("truck", "bus"),
        ("bus", "car"), ("car", "bus"),
    }
    known_nonveh_pairs = {
        ("pedestrian", "rider"), ("rider", "pedestrian"),
        ("motorcycle", "bicycle"), ("bicycle", "motorcycle"),
        ("traffic light", "traffic sign"), ("traffic sign", "traffic light"),
    }
    sw_geo_margin_max = 0.0
    sw_iou_margin_max = 0.0
    sw_nonveh_max = 0.0
    sw_clean_cnt = 0
    for i, a in enumerate(anns):
        same_c_m = 0.0
        best_diff_m = None
        best_diff_sc = 0.0
        for mp in merged_preds:
            ov = compute_iou(a.bbox, mp.bbox)
            if ov < 0.45:
                continue
            if mp.category == a.category:
                same_c_m = max(same_c_m, mp.confidence)
            else:
                if any(
                    k != i and anns[k].category == mp.category and compute_iou(anns[k].bbox, mp.bbox) >= 0.28
                    for k in range(n_a)
                ):
                    continue
                is_d = mp.has_full and mp.has_sahi
                geo_c = math.sqrt(max(0.0, mp.full_conf) * max(0.0, mp.sahi_conf)) if is_d else 0.0
                eff_c = geo_c if is_d else (mp.confidence * (0.95 if a.area >= 8000.0 and mp.has_full else 0.75))
                if eff_c * ov > best_diff_sc:
                    best_diff_sc = eff_c * ov
                    best_diff_m = (mp, ov, geo_c, eff_c)
        if best_diff_m is None:
            continue
        mp, ov, geo_c, eff_c = best_diff_m
        pair = (a.category, mp.category)
        margin_m = max(0.0, eff_c - 0.85 * same_c_m)
        iou_margin_m = margin_m * ov
        sw_geo_margin_max = max(sw_geo_margin_max, max(0.0, geo_c - 0.85 * same_c_m))
        sw_iou_margin_max = max(sw_iou_margin_max, iou_margin_m)
        if pair not in ambig_veh_pairs and pair in known_nonveh_pairs:
            sw_nonveh_max = max(sw_nonveh_max, iou_margin_m)
        if iou_margin_m >= 0.48:
            sw_clean_cnt += 1

    denom = max(1.0, float(n_a))
    return {
        "vis_n_preds": float(n_p),
        "vis_pred_ann_diff": float(n_p - n_a),
        "vis_pred_ann_ratio": float(n_p) / denom,
        "vis_unm_pred_cnt": float(len(unm_pred_scores)),
        "vis_unm_pred_ratio": float(len(unm_pred_scores)) / denom,
        "vis_unm_pred_votes2_cnt": float(unm_pred_votes2),
        "vis_unm_pred_top1": float(max(unm_pred_scores, default=0.0)),
        "vis_unm_pred_top3_sum": float(sum(sorted(unm_pred_scores, reverse=True)[:3])),
        "vis_unm_ann_cnt": float(len(unm_ann_areas)),
        "vis_unm_ann_ratio": float(len(unm_ann_areas)) / denom,
        "vis_unm_ann_max_area": float(max(unm_ann_areas, default=0.0)),
        "vis_unm_ann_sky_max_area": float(max(unm_ann_sky_areas, default=0.0)),
        "vis_matched_iou_mean": float(np.mean(matched_ious)) if matched_ious else 1.0,
        "vis_matched_iou_p10": float(np.percentile(matched_ious, 10)) if matched_ious else 1.0,
        "vis_matched_iou_min": float(min(matched_ious, default=1.0)),
        "vis_contain_gap_top2_sum": float(sum(sorted(contain_gaps_raw, reverse=True)[:2])),
        "vis_disagree_cnt": float(len(disagree_confs)),
        "vis_disagree_max": float(max(disagree_confs, default=0.0)),
        "vis_disagree_sum": float(sum(disagree_confs)),
        "vis_max_dup_iou": float(max_dup_iou),
        "vis_max_dup_ioa": float(max_dup_ioa),
        "vis_occ_unflagged_top2_sum": float(sum(sorted(occ_covs, reverse=True)[:2])),
        "vis_occ_unflagged_cnt25": float(sum(1 for c in occ_covs if c >= 0.25)),
        "vis_suspect_per_box": float(total_suspect_regions) / denom,
        "vis_risk_per_box": float(raw_issue_sum) / denom,
        "vis_swap_full_max": float(mx_full_sw),
        "vis_swap_dual_max": float(mx_dual_sw),
        "vis_swap_cnt": float(cnt_sw),
        "vis_bnd_min_full_iou": float(min_full_iou),
        "vis_bnd_area_gap_max": float(max_area_gap),
        "vis_bnd_sub072_cnt": float(bnd_sub072_cnt),
        "vis_bnd_w_gap_sum": float(bnd_w_gap),
        "vis_ghost_upper_cnt": float(ghost_upper_cnt),
        "vis_ghost_clear_max_area": float(ghost_clear_max_area),
        "vis_unm_dual_max": float(dual_miss_max),
        "vis_unm_dual_sum": float(dual_miss_sum),
        "vis_det_2to1_dups": float(sum(1 for c in pred_claim if c >= 2)),
        "vis_bnd_sym3_max": float(bnd_sym3_max),
        "vis_bnd_sym4_max": float(bnd_sym4_max),
        "vis_bnd_sym3_w_max": float(bnd_sym3_w_max),
        "vis_bnd_sym4_w_max": float(bnd_sym4_w_max),
        "vis_bnd_sym3_cnt": float(bnd_sym3_cnt),
        "vis_bnd_clean_min_iou": float(bnd_clean_min_iou),
        "vis_bnd_clean_log_scale_max": float(bnd_clean_log_scale_max),
        "vis_bnd_edge2nd_w_max": float(bnd_edge2nd_w_max),
        "vis_bnd_cgap_sym_max": float(bnd_cgap_sym_max),
        "vis_miss_geo_dual_max": float(miss_geo_dual_max),
        "vis_miss_geo_dual_sum": float(miss_geo_dual_sum),
        "vis_miss_veh_dual_max": float(miss_veh_dual_max),
        "vis_miss_area_w_max": float(miss_area_w_max),
        "vis_swap_geo_margin_max": float(sw_geo_margin_max),
        "vis_swap_iou_margin_max": float(sw_iou_margin_max),
        "vis_swap_nonveh_max": float(sw_nonveh_max),
        "vis_swap_clean_cnt": float(sw_clean_cnt),
    }


def _dedupe_suspect_regions(regions: list[SuspectRegion]) -> list[SuspectRegion]:
    """Deduplicate overlapping alerts of the same issue_type, keeping higher risk_contribution."""
    kept: list[SuspectRegion] = []
    for cand in sorted(regions, key=lambda item: item.risk_contribution, reverse=True):
        is_dup = False
        for cur in kept:
            if cur.issue_type != cand.issue_type:
                continue
            if cand.annotation_id is not None and cur.annotation_id == cand.annotation_id:
                is_dup = True
                break
            if cand.bbox_hint is not None and cur.bbox_hint is not None:
                if (
                    compute_iou(cand.bbox_hint, cur.bbox_hint) >= 0.35
                    or compute_ioa(cand.bbox_hint, cur.bbox_hint) >= 0.70
                ):
                    is_dup = True
                    break
            elif cand.annotation_id is None and cur.annotation_id is None and cand.target_class == cur.target_class:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


_ISSUE_TO_GROUP: dict[str, str] = {
    "MISSING_OBJECT": "completeness",
    "CLASS_CONFUSION": "taxonomy",
    "OUT_OF_SCOPE_CLASS": "taxonomy",
    "BOUNDARY_MISMATCH": "geometry",
    "DUPLICATE_BOX": "geometry",
    "PERSPECTIVE_OUTLIER": "geometry",
    "OCCLUSION_CONFLICT": "attributes",
    "TRUNCATION_CONFLICT": "attributes",
    "GHOST_BOX": "geometry",
}


def compute_guideline_weighted_risk(
    reasons: list[SuspectRegion],
    is_low_vis: bool,
    profile: GuidelineProfile,
) -> float:
    """Compute dynamic risk sum weighted by the active GuidelineProfile."""
    weights = profile.scoring_weights
    low_vis_mult = float(weights.get("low_vis_boost", 1.15)) if (is_low_vis and profile.flag_low_visibility_context) else 1.0
    vru_mult = float(weights.get("safety_vru_mult", 1.50))
    total = 0.0
    for rs in reasons:
        if not profile.enabled_checks.get(rs.issue_type, True):
            continue
        grp = _ISSUE_TO_GROUP.get(rs.issue_type, "geometry")
        gw = float(weights.get(grp, 1.0))
        sw = vru_mult if rs.target_class in VULNERABLE_ROAD_USERS else 1.0
        total += float(rs.risk_contribution) * gw * (0.7 + 0.3 * sw)
    return float(total * low_vis_mult)


def extract_batch_signals(
    frames: list[FrameRecord],
    config: dict[str, Any],
    guideline: GuidelineProfile | None = None,
) -> tuple[pd.DataFrame, dict[str, list[SuspectRegion]]]:
    """Run all 4 signal streams + CCCL + continuous vision features over a batch of frames.

    Returns:
        (feature_df, reasons_by_image_id)
    """
    if guideline is not None:
        config = apply_guideline_to_config(config, guideline)
    active_guideline = guideline if guideline is not None else guideline_from_config(config)
    has_real_telemetry = (
        len(frames) >= 3
        and float(np.std([float(f.scene_attrs.annotation_time_sec) for f in frames])) > 0.5
    )

    sec_per_box_samples = [
        max(0.2, (f.scene_attrs.annotation_time_sec - 6.0) / max(1, len(f.annotations)))
        for f in frames
        if len(f.annotations) >= 3
    ]
    median_spb = float(np.median(sec_per_box_samples)) if sec_per_box_samples else 3.8
    median_spb = float(np.clip(median_spb, 1.5, 8.0))
    batch_geom_stats = build_batch_geometry_stats(frames, config)
    cccl_thresholds = estimate_cleanlab_class_thresholds(frames, config)

    rows: list[dict[str, Any]] = []
    reasons_map: dict[str, list[SuspectRegion]] = {}

    for frame in frames:
        f_mdl, r_mdl = evaluate_model_disagreement(frame, config)
        f_cccl, r_cccl = evaluate_cccl_frame(frame, config, class_thresholds=cccl_thresholds)
        f_geo, r_geo = evaluate_geometry_and_attribute_rules(
            frame, config, batch_stats=batch_geom_stats
        )
        f_scn, r_scn = evaluate_scene_and_telemetry(frame, config, batch_median_sec_per_box=median_spb)

        if not has_real_telemetry:
            if len(frames) >= 3 or (
                abs(float(frame.scene_attrs.annotation_time_sec) - 25.0) < 1e-6
                and f_scn["tel_is_rushed"] < 0.5
            ):
                r_scn = [r for r in r_scn if r.issue_type != "RUSHED_ANNOTATION"]
                f_scn["tel_speed_ratio"] = 1.0
                f_scn["tel_is_rushed"] = 0.0

        has_cccl_votes = any("__votes__" in (p.class_probs or {}) for p in frame.predictions)
        if has_cccl_votes:
            r_mdl_filtered = [
                r for r in r_mdl if r.issue_type not in {"MISSING_OBJECT", "GHOST_BOX", "CLASS_CONFUSION"}
            ]
        else:
            r_mdl_filtered = r_mdl

        all_reasons = _dedupe_suspect_regions(r_cccl + r_mdl_filtered + r_geo + r_scn)
        reasons_map[frame.image_id] = all_reasons

        raw_issue_sum = (
            f_mdl["mdl_missing_risk_sum"]
            + f_mdl["mdl_class_conflict_sum"]
            + f_mdl["mdl_boundary_gap_sum"]
            + 20.0 * f_mdl["mdl_ghost_box_count"]
            + 18.0 * f_geo["geom_total_rule_violations"]
            + 24.0 * f_cccl["cccl_overlooked_safety_max"]
            + 20.0 * f_cccl["cccl_swap_max"]
            + 18.0 * f_cccl["cccl_contain_gap_max"]
        )
        hazard_amplified_risk = raw_issue_sum * (1.0 + 0.35 * f_scn["scene_hazard_index"])
        total_suspect_regions = float(len(all_reasons))
        f_vis = _extract_continuous_vision_features(frame, total_suspect_regions, raw_issue_sum)

        row: dict[str, Any] = {"image_id": frame.image_id}
        row.update(f_mdl)
        row.update(f_cccl)
        row.update(f_geo)
        row.update(f_scn)
        row["total_suspect_regions"] = total_suspect_regions
        row["raw_issue_sum"] = float(raw_issue_sum)
        row["hazard_amplified_risk"] = float(hazard_amplified_risk)
        row["sam_trunc_max_span"] = 0.0
        row["sam_trunc_min_dist"] = 999.0
        row["sam_occ_max_fg_ratio"] = 0.0
        row["sam_occ_max_core_ratio"] = 0.0
        is_low_vis = bool(f_scn.get("scene_is_night", 0.0) > 0.5 or f_scn.get("scene_is_adverse_weather", 0.0) > 0.5)
        row["guideline_weighted_risk"] = compute_guideline_weighted_risk(
            all_reasons, is_low_vis=is_low_vis, profile=active_guideline
        )
        row.update(f_vis)
        rows.append(row)

    feature_df = pd.DataFrame(rows)
    if config.get("signals", {}).get("sam_refiner", {}).get("enabled", False):
        refine_batch_geometry_with_sam(
            frames, feature_df, reasons_map, config, batch_stats=batch_geom_stats
        )
        for ridx, f in enumerate(frames):
            is_low_vis = bool(
                float(feature_df.at[ridx, "scene_is_night"]) > 0.5
                or float(feature_df.at[ridx, "scene_is_adverse_weather"]) > 0.5
            )
            feature_df.at[ridx, "guideline_weighted_risk"] = compute_guideline_weighted_risk(
                reasons_map.get(f.image_id, []), is_low_vis=is_low_vis, profile=active_guideline
            )
    return feature_df, reasons_map
