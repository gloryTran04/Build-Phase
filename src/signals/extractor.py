"""Batch feature & suspect region orchestrator across all SpotlightQC signal streams + CCCL."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.schemas import FrameRecord, SuspectRegion
from src.signals.cccl_confident_learning import evaluate_cccl_frame
from src.signals.domain_adaptation import estimate_domain_cleanlab_thresholds
from src.signals.geometry_rules import (
    build_batch_geometry_stats,
    compute_ioa,
    compute_iou,
    evaluate_geometry_and_attribute_rules,
)
from src.signals.model_disagreement import evaluate_model_disagreement
from src.signals.scene_and_telemetry import evaluate_scene_and_telemetry


def dedupe_suspect_regions(regions: list[SuspectRegion]) -> list[SuspectRegion]:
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


def _apply_guideline_scope(regions: list[SuspectRegion], sig_cfg: dict[str, Any]) -> list[SuspectRegion]:
    """Drop suspects that the active annotation guideline does not ask annotators to fix.

    Covers every source (CCCL, model disagreement, geometry) in one place:
    switched-off detectors, out-of-scope classes, and objects below the guideline size floor.
    """
    enabled = sig_cfg.get("enabled_checks") or {}
    allowed = {str(c) for c in (sig_cfg.get("allowed_classes") or [])}
    min_area = float(sig_cfg.get("guideline_min_box_area_px", 0.0) or 0.0)
    if not allowed and min_area <= 0.0 and all(bool(v) for v in enabled.values()):
        return regions
    kept: list[SuspectRegion] = []
    for r in regions:
        if not bool(enabled.get(r.issue_type, True)):
            continue
        if r.issue_type == "MISSING_OBJECT":
            if allowed and r.target_class not in allowed:
                continue
            if min_area > 0.0 and r.bbox_hint:
                bw = max(0.0, r.bbox_hint[2] - r.bbox_hint[0])
                bh = max(0.0, r.bbox_hint[3] - r.bbox_hint[1])
                if bw * bh < min_area:
                    continue
        if r.issue_type == "CLASS_CONFUSION" and allowed and "->" in r.pattern_key:
            suggested = r.pattern_key.split("->", 1)[1].split(":", 1)[0]
            if suggested not in allowed:
                continue
        kept.append(r)
    return kept


def build_batch_signal_context(
    frames: list[FrameRecord],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Pre-compute batch-level geometry stats, domain Cleanlab thresholds, and telemetry baseline."""
    has_real_telemetry = (
        len(frames) >= 3 and float(np.std([float(f.scene_attrs.annotation_time_sec) for f in frames])) > 0.5
    )
    sec_per_box_samples = [
        max(0.2, (f.scene_attrs.annotation_time_sec - 6.0) / max(1, len(f.annotations)))
        for f in frames
        if len(f.annotations) >= 3
    ]
    median_spb = float(np.median(sec_per_box_samples)) if sec_per_box_samples else 3.8
    median_spb = float(np.clip(median_spb, 1.5, 8.0))
    return {
        "has_real_telemetry": has_real_telemetry,
        "median_spb": median_spb,
        "batch_geom_stats": build_batch_geometry_stats(frames, config),
        "cccl_thresholds": estimate_domain_cleanlab_thresholds(frames, config),
        "n_batch_frames": len(frames),
    }


def extract_single_frame_signals(
    frame: FrameRecord,
    config: dict[str, Any],
    signal_ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[SuspectRegion]]:
    """Run every signal stream and CCCL on one frame (used for live re-scoring after an edit)."""
    ctx = signal_ctx or {}
    has_real_telemetry = bool(ctx.get("has_real_telemetry", False))
    median_spb = float(ctx.get("median_spb", 3.8))
    batch_geom_stats = ctx.get("batch_geom_stats")
    cccl_thresholds = ctx.get("cccl_thresholds")
    n_batch_frames = int(ctx.get("n_batch_frames", 1))

    f_mdl, r_mdl = evaluate_model_disagreement(frame, config)
    f_cccl, r_cccl = evaluate_cccl_frame(frame, config, class_thresholds=cccl_thresholds)
    f_geo, r_geo = evaluate_geometry_and_attribute_rules(frame, config, batch_stats=batch_geom_stats)
    f_scn, r_scn = evaluate_scene_and_telemetry(frame, config, batch_median_sec_per_box=median_spb)

    if not has_real_telemetry and (
        n_batch_frames >= 3
        or (abs(float(frame.scene_attrs.annotation_time_sec) - 25.0) < 1e-6 and f_scn["tel_is_rushed"] < 0.5)
    ):
        r_scn = [r for r in r_scn if r.issue_type != "RUSHED_ANNOTATION"]
        f_scn["tel_speed_ratio"] = 1.0
        f_scn["tel_is_rushed"] = 0.0

    has_cccl_votes = any("__votes__" in (p.class_probs or {}) for p in frame.predictions)
    if has_cccl_votes:
        r_mdl_filtered = [r for r in r_mdl if r.issue_type not in {"MISSING_OBJECT", "GHOST_BOX", "CLASS_CONFUSION"}]
    else:
        r_mdl_filtered = r_mdl

    all_reasons = _apply_guideline_scope(
        dedupe_suspect_regions(r_cccl + r_mdl_filtered + r_geo + r_scn), config.get("signals", {})
    )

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

    row: dict[str, Any] = {"image_id": frame.image_id}
    row.update(f_mdl)
    row.update(f_cccl)
    row.update(f_geo)
    row.update(f_scn)
    row["total_suspect_regions"] = float(len(all_reasons))
    row["raw_issue_sum"] = float(raw_issue_sum)
    row["hazard_amplified_risk"] = float(hazard_amplified_risk)
    return row, all_reasons


def extract_batch_signals(
    frames: list[FrameRecord],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, list[SuspectRegion]]]:
    """Run all 4 signal streams + CCCL over a batch of frames.

    Returns:
        (feature_df, reasons_by_image_id)
    """
    ctx = build_batch_signal_context(frames, config)
    rows: list[dict[str, Any]] = []
    reasons_map: dict[str, list[SuspectRegion]] = {}

    for frame in frames:
        row, all_reasons = extract_single_frame_signals(frame, config, signal_ctx=ctx)
        reasons_map[frame.image_id] = all_reasons
        rows.append(row)

    feature_df = pd.DataFrame(rows)
    if config.get("signals", {}).get("sam_refiner", {}).get("enabled", False):
        # Imported lazily: the refiner needs opencv + ultralytics, which CPU-only installs skip.
        from src.signals.sam_refiner import refine_batch_geometry_with_sam

        refine_batch_geometry_with_sam(frames, feature_df, reasons_map, config, batch_stats=ctx["batch_geom_stats"])
    return feature_df, reasons_map
