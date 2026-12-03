"""Evaluation metrics for M13: Error Recall@20%, Safety Recall, Lift, and Review Time Saved."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.schemas import ErrorGroundTruth, FrameRecord


def evaluate_ranking_metrics(
    scores: np.ndarray,
    frames: list[FrameRecord],
    ground_truths: list[ErrorGroundTruth],
    config: dict[str, Any],
    method_name: str = "SpotlightQC",
    uses_spotlight_pinpoint: bool = True,
) -> dict[str, Any]:
    """Compute official M13 Baseline -> Pilot metrics for a given risk score ordering."""
    n_frames = len(frames)
    if n_frames == 0:
        raise ValueError("Cannot evaluate empty frame list.")

    order = np.argsort(-scores, kind="mergesort")
    has_err = np.array([1 if gt.has_error else 0 for gt in ground_truths], dtype=np.int32)[order]
    has_safety = np.array(
        [1 if gt.has_safety_critical_error else 0 for gt in ground_truths], dtype=np.int32
    )[order]
    bug_counts = np.array([len(gt.injected_errors) for gt in ground_truths], dtype=np.int32)[order]

    total_err_frames = max(1, int(has_err.sum()))
    total_safety_frames = max(1, int(has_safety.sum()))
    total_bugs = max(1, int(bug_counts.sum()))

    def _recall_at_pct(arr: np.ndarray, total: int, pct: float) -> float:
        k = max(1, int(round(n_frames * (pct / 100.0))))
        return float(arr[:k].sum() / total)

    k20 = max(1, int(round(n_frames * 0.20)))
    recall_10 = _recall_at_pct(has_err, total_err_frames, 10.0)
    recall_20 = _recall_at_pct(has_err, total_err_frames, 20.0)
    recall_30 = _recall_at_pct(has_err, total_err_frames, 30.0)
    bug_recall_20 = _recall_at_pct(bug_counts, total_bugs, 20.0)
    safety_recall_20 = _recall_at_pct(has_safety, total_safety_frames, 20.0)
    precision_20 = float(has_err[:k20].mean())
    lift_20 = recall_20 / 0.20

    # Review Time Calculation (Baseline 100% Sequential vs Top-20% Triage)
    triage_cfg = config["triage"]
    base_sec = float(triage_cfg.get("avg_manual_sec_per_image_base", 14.0))
    per_box_sec = float(triage_cfg.get("avg_manual_sec_per_box", 1.35))
    speedup = float(triage_cfg.get("spotlight_speedup_factor", 0.48))

    manual_secs = np.array(
        [
            base_sec
            + per_box_sec
            * len(frames[i].annotations)
            * (1.18 if frames[i].scene_attrs.timeofday == "night" else 1.0)
            for i in order
        ],
        dtype=np.float64,
    )
    baseline_total_sec = float(manual_secs.sum())

    if uses_spotlight_pinpoint:
        # SpotlightQC shows exact suspect box hints -> faster per-frame inspection too
        top20_sec = float(np.sum(np.maximum(4.5, manual_secs[:k20] * speedup + 4.4)))
    else:
        # Without region pinpointing, reviewer still scans every box in the top-20% frames manually
        top20_sec = float(manual_secs[:k20].sum())

    review_time_saved_top20_pct = (1.0 - top20_sec / max(baseline_total_sec, 1e-6)) * 100.0

    # Also compute % frames & % time needed to capture 80% of all errors
    cum_err = np.cumsum(has_err) / total_err_frames
    idx_80 = int(np.searchsorted(cum_err, 0.80))
    idx_80 = min(n_frames - 1, idx_80)
    pct_frames_for_80_recall = (idx_80 + 1) / n_frames * 100.0
    if uses_spotlight_pinpoint:
        sec_for_80 = float(np.sum(np.maximum(4.5, manual_secs[: idx_80 + 1] * speedup + 4.4)))
    else:
        sec_for_80 = float(manual_secs[: idx_80 + 1].sum())
    time_saved_at_80_recall_pct = (1.0 - sec_for_80 / max(baseline_total_sec, 1e-6)) * 100.0

    return {
        "method": method_name,
        "total_frames": n_frames,
        "total_error_frames": int(has_err.sum()),
        "error_recall_at_10pct": round(recall_10 * 100.0, 2),
        "error_recall_at_20pct": round(recall_20 * 100.0, 2),
        "error_recall_at_30pct": round(recall_30 * 100.0, 2),
        "bug_instance_recall_at_20pct": round(bug_recall_20 * 100.0, 2),
        "safety_critical_recall_at_20pct": round(safety_recall_20 * 100.0, 2),
        "precision_at_20pct": round(precision_20 * 100.0, 2),
        "lift_at_20pct": round(lift_20, 2),
        "baseline_100pct_minutes": round(baseline_total_sec / 60.0, 2),
        "top20_review_minutes": round(top20_sec / 60.0, 2),
        "review_time_saved_top20_pct": round(review_time_saved_top20_pct, 2),
        "pct_frames_for_80pct_recall": round(pct_frames_for_80_recall, 2),
        "time_saved_at_80pct_recall": round(time_saved_at_80_recall_pct, 2),
    }


def build_cumulative_gain_curve(
    method_scores: dict[str, np.ndarray],
    ground_truths: list[ErrorGroundTruth],
) -> pd.DataFrame:
    """Build cumulative error capture curves (0%..100% reviewed frames) across methods."""
    n = len(ground_truths)
    gt_arr = np.array([1 if gt.has_error else 0 for gt in ground_truths], dtype=np.float64)
    total_err = max(1.0, float(gt_arr.sum()))
    checkpoints = np.linspace(0.0, 1.0, 51)

    rows: list[dict[str, Any]] = []
    for method, scores in method_scores.items():
        order = np.argsort(-scores, kind="mergesort")
        cum_recall = np.concatenate([[0.0], np.cumsum(gt_arr[order]) / total_err])
        for frac in checkpoints:
            idx = int(round(frac * n))
            rows.append(
                {
                    "method": method,
                    "reviewed_pct": round(frac * 100.0, 1),
                    "captured_error_pct": round(float(cum_recall[idx]) * 100.0, 2),
                }
            )
    return pd.DataFrame(rows)
