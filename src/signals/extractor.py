"""Batch feature & suspect region orchestrator across all 4 SpotlightQC signal streams."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.schemas import FrameRecord, SuspectRegion
from src.signals.geometry_rules import (
    build_batch_geometry_stats,
    evaluate_geometry_and_attribute_rules,
)
from src.signals.model_disagreement import evaluate_model_disagreement
from src.signals.scene_and_telemetry import evaluate_scene_and_telemetry


def extract_batch_signals(
    frames: list[FrameRecord],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, list[SuspectRegion]]]:
    """Run all 4 signal streams over a batch of frames.

    Returns:
        (feature_df, reasons_by_image_id)
    """
    # Estimate batch median seconds per box and self-calibrated geometry stats
    sec_per_box_samples = [
        max(0.2, (f.scene_attrs.annotation_time_sec - 6.0) / max(1, len(f.annotations)))
        for f in frames
        if len(f.annotations) >= 3
    ]
    median_spb = float(np.median(sec_per_box_samples)) if sec_per_box_samples else 3.8
    median_spb = float(np.clip(median_spb, 1.5, 8.0))
    batch_geom_stats = build_batch_geometry_stats(frames, config)

    rows: list[dict[str, Any]] = []
    reasons_map: dict[str, list[SuspectRegion]] = {}

    for frame in frames:
        f_mdl, r_mdl = evaluate_model_disagreement(frame, config)
        f_geo, r_geo = evaluate_geometry_and_attribute_rules(
            frame, config, batch_stats=batch_geom_stats
        )
        f_scn, r_scn = evaluate_scene_and_telemetry(frame, config, batch_median_sec_per_box=median_spb)

        all_reasons = sorted(
            r_mdl + r_geo + r_scn,
            key=lambda item: item.risk_contribution,
            reverse=True,
        )
        reasons_map[frame.image_id] = all_reasons

        # Interaction feature: suspect issues amplified by scene optical hazard
        raw_issue_sum = (
            f_mdl["mdl_missing_risk_sum"]
            + f_mdl["mdl_class_conflict_sum"]
            + f_mdl["mdl_boundary_gap_sum"]
            + 20.0 * f_mdl["mdl_ghost_box_count"]
            + 18.0 * f_geo["geom_total_rule_violations"]
        )
        hazard_amplified_risk = raw_issue_sum * (1.0 + 0.35 * f_scn["scene_hazard_index"])

        row: dict[str, Any] = {"image_id": frame.image_id}
        row.update(f_mdl)
        row.update(f_geo)
        row.update(f_scn)
        row["total_suspect_regions"] = float(len(all_reasons))
        row["raw_issue_sum"] = float(raw_issue_sum)
        row["hazard_amplified_risk"] = float(hazard_amplified_risk)
        rows.append(row)

    feature_df = pd.DataFrame(rows)
    return feature_df, reasons_map
