"""Explainable Review Queue Builder, Active False-Alarm Suppression & Smart Stopping."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from src.schemas import FrameRecord, RankedFrameResult, SuspectRegion


def assign_priority_tier(risk_score: float) -> str:
    if risk_score >= 72.0:
        return "CRITICAL"
    if risk_score >= 48.0:
        return "HIGH"
    if risk_score >= 25.0:
        return "MEDIUM"
    return "LOW"


def build_cvat_deep_link(
    base_url: str,
    task_id: int,
    job_id: int,
    cvat_frame: int,
) -> str:
    clean_base = base_url.rstrip("/")
    return f"{clean_base}/tasks/{task_id}/jobs/{job_id}?frame={cvat_frame}"


def build_ranked_review_queue(
    frames: list[FrameRecord],
    feature_df: pd.DataFrame,
    reasons_by_image_id: dict[str, list[SuspectRegion]],
    raw_probs: np.ndarray,
    config: dict[str, Any],
) -> list[RankedFrameResult]:
    """Assemble and sort the Explainable Ranked Review Queue (M13 core deliverable)."""
    triage_cfg = config["triage"]
    cvat_cfg = config["cvat"]
    base_sec = float(triage_cfg.get("avg_manual_sec_per_image_base", 14.0))
    per_box_sec = float(triage_cfg.get("avg_manual_sec_per_box", 1.35))
    speedup = float(triage_cfg.get("spotlight_speedup_factor", 0.48))

    feat_records = feature_df.to_dict(orient="records")
    unsorted_items: list[RankedFrameResult] = []

    for idx, frame in enumerate(frames):
        prob = float(raw_probs[idx])
        risk_score = round(prob * 100.0, 2)
        reasons = list(reasons_by_image_id.get(frame.image_id, []))

        # Ensure every elevated-risk frame has at least one human-readable reason card
        if not reasons and risk_score >= 30.0:
            sa = frame.scene_attrs
            reasons.append(
                SuspectRegion(
                    issue_type="HIGH_COMPLEXITY_SCENE",
                    severity="LOW",
                    risk_contribution=round(risk_score * 0.25, 1),
                    bbox_hint=None,
                    annotation_id=None,
                    target_class="scene",
                    pattern_key=f"COMPLEX_SCENE:{sa.timeofday}:{sa.weather}",
                    message_vi=(
                        f"Ảnh độ khó cao ({sa.timeofday}, {sa.weather}, {len(frame.annotations)} box) "
                        f"— nên kiểm tra lướt nhanh"
                    ),
                    message_en=(
                        f"Hard scene ({sa.timeofday}, {sa.weather}, {len(frame.annotations)} boxes) "
                        f"— worth a quick look"
                    ),
                )
            )

        manual_sec = base_sec + per_box_sec * len(frame.annotations) * (
            1.18 if frame.scene_attrs.timeofday == "night" else 1.0
        )
        # SpotlightQC pinpoints the exact suspect boxes instead of scanning all N boxes
        n_suspect = max(1, min(len(reasons), 4))
        spotlight_sec = max(4.5, manual_sec * speedup + 2.2 * n_suspect)

        cvat_url = build_cvat_deep_link(
            base_url=str(cvat_cfg["base_url"]),
            task_id=int(cvat_cfg["default_task_id"]),
            job_id=int(cvat_cfg["default_job_id"]),
            cvat_frame=frame.cvat_frame,
        )

        f_dict = {
            k: float(v)
            for k, v in feat_records[idx].items()
            if k != "image_id" and isinstance(v, (int, float, np.number))
        }

        unsorted_items.append(
            RankedFrameResult(
                rank=0,
                image_id=frame.image_id,
                cvat_frame=frame.cvat_frame,
                risk_score=risk_score,
                raw_prob=prob,
                priority_tier=assign_priority_tier(risk_score),
                estimated_manual_sec=manual_sec,
                estimated_spotlight_sec=spotlight_sec,
                cvat_url=cvat_url,
                reasons=reasons[:5],
                feature_dict=f_dict,
            )
        )

    sorted_items = sorted(unsorted_items, key=lambda r: r.risk_score, reverse=True)
    for rank_idx, item in enumerate(sorted_items, start=1):
        item.rank = rank_idx
    return sorted_items


def recompute_queue_with_dismissed_patterns(
    queue: list[RankedFrameResult],
    dismissed_pattern_keys: set[str],
) -> list[RankedFrameResult]:
    """Suppress alert patterns the reviewer marked as false alarms, across the whole batch."""
    if not dismissed_pattern_keys:
        return queue

    updated: list[RankedFrameResult] = []
    for item in queue:
        cloned = copy.deepcopy(item)
        removed_contrib = 0.0
        kept_reasons: list[SuspectRegion] = []
        for r in cloned.reasons:
            if r.pattern_key in dismissed_pattern_keys:
                removed_contrib += r.risk_contribution
            else:
                kept_reasons.append(r)

        if removed_contrib > 0.0:
            penalty = min(cloned.risk_score - 3.0, removed_contrib * 1.15)
            cloned.risk_score = round(max(2.0, cloned.risk_score - penalty), 2)
            cloned.raw_prob = round(cloned.risk_score / 100.0, 4)
            cloned.priority_tier = assign_priority_tier(cloned.risk_score)
            cloned.reasons = kept_reasons

        updated.append(cloned)

    updated.sort(key=lambda r: r.risk_score, reverse=True)
    for idx, item in enumerate(updated, start=1):
        item.rank = idx
    return updated


def compute_smart_stopping_summary(
    queue: list[RankedFrameResult],
    budget_pct: float,
    config: dict[str, Any],
    live_decisions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute QC Lead's Time Budget forecast and Safe Stopping recommendation."""
    n_total = max(1, len(queue))
    k_budget = max(1, int(round(n_total * (budget_pct / 100.0))))

    total_expected_bugs = sum(item.raw_prob for item in queue)
    captured_expected_bugs = sum(item.raw_prob for item in queue[:k_budget])
    estimated_recall_pct = (captured_expected_bugs / max(total_expected_bugs, 1e-6)) * 100.0

    total_manual_min = sum(item.estimated_manual_sec for item in queue) / 60.0
    pilot_budget_min = sum(item.estimated_spotlight_sec for item in queue[:k_budget]) / 60.0
    time_saved_pct = max(0.0, (1.0 - pilot_budget_min / max(total_manual_min, 1e-6)) * 100.0)

    # Check consecutive low-risk / clean tail for Safe Stopping signal
    window = int(config["triage"].get("safe_stopping_window", 25))
    max_tail_err = float(config["triage"].get("safe_stopping_max_error_rate", 0.04))

    recommended_stop_rank = n_total
    probs = [item.raw_prob for item in queue]
    for idx in range(window, n_total + 1):
        window_mean_prob = float(np.mean(probs[idx - window : idx]))
        if window_mean_prob <= max_tail_err * 2.5:
            recommended_stop_rank = idx - window // 2
            break

    # If live reviewer decisions exist ("confirmed_bug" vs "clean_pass" / "false_alarm"), evaluate live hit rate
    live_safe_to_stop = False
    recent_hit_rate: float | None = None
    if live_decisions and len(live_decisions) >= min(10, window):
        reviewed_in_order = [item for item in queue if item.image_id in live_decisions]
        tail = reviewed_in_order[-min(len(reviewed_in_order), window) :]
        hits = sum(1 for item in tail if live_decisions[item.image_id] == "confirmed_bug")
        recent_hit_rate = hits / max(1, len(tail))
        live_safe_to_stop = len(tail) >= min(10, window) and recent_hit_rate <= max_tail_err

    return {
        "total_frames": n_total,
        "budget_pct": budget_pct,
        "frames_to_review": k_budget,
        "estimated_error_capture_pct": round(min(99.5, estimated_recall_pct), 1),
        "baseline_100pct_manual_minutes": round(total_manual_min, 1),
        "spotlight_budget_minutes": round(pilot_budget_min, 1),
        "estimated_time_saved_pct": round(time_saved_pct, 1),
        "recommended_stop_rank": recommended_stop_rank,
        "recommended_stop_pct": round(recommended_stop_rank / n_total * 100.0, 1),
        "live_recent_hit_rate": recent_hit_rate,
        "live_safe_to_stop": live_safe_to_stop,
    }
