"""Workspace-level reports: per-detector audit, review-budget curve and per-domain breakdown."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.schemas import RankedFrameResult
from src.signals.domain_adaptation import OPERATIONAL_DOMAINS, assign_frame_domain
from src.workspace.bundle import DatasetBundle
from src.workspace.detectors import ALL_12_DETECTOR_SPECS


def detector_audit(bundle: DatasetBundle, active_budget_pct: float = 20.0) -> list[dict[str, Any]]:
    n = max(1, len(bundle.queue))
    k20 = max(1, int(round(n * 0.20)))
    k30 = max(1, int(round(n * 0.30)))
    k_act = max(1, int(round(n * np.clip(active_budget_pct, 1.0, 100.0) / 100.0)))

    top20_ids = {q.image_id for q in bundle.queue[:k20]}
    top30_ids = {q.image_id for q in bundle.queue[:k30]}
    act_ids = {q.image_id for q in bundle.queue[:k_act]}

    rows: list[dict[str, Any]] = []
    for spec in ALL_12_DETECTOR_SPECS:
        code = spec["code"]
        flagged_ids = [
            q.image_id
            for q in bundle.queue
            if any(r.issue_type == code for r in bundle.reasons_by_id.get(q.image_id, []))
        ]
        total_f = len(flagged_ids)
        in_20 = sum(1 for iid in flagged_ids if iid in top20_ids)
        in_30 = sum(1 for iid in flagged_ids if iid in top30_ids)
        in_act = sum(1 for iid in flagged_ids if iid in act_ids)
        rows.append(
            {
                **spec,
                "flagged_frames": total_f,
                "captured_at_20_pct": round(in_20 / total_f * 100.0, 1) if total_f else 100.0,
                "captured_at_30_pct": round(in_30 / total_f * 100.0, 1) if total_f else 100.0,
                "captured_at_active_pct": round(in_act / total_f * 100.0, 1) if total_f else 100.0,
            }
        )
    return rows


def budget_curve(bundle: DatasetBundle) -> list[dict[str, Any]]:
    budgets = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
    n = max(1, len(bundle.queue))
    has_gt = bool(bundle.ground_truths and len(bundle.ground_truths) == len(bundle.frames))
    curve: list[dict[str, Any]] = []

    total_prob = max(sum(q.raw_prob for q in bundle.queue), 1e-6)
    total_man_min = max(sum(q.estimated_manual_sec for q in bundle.queue) / 60.0, 1e-6)
    gts = bundle.ground_truths or []
    total_gt_err = max(1, sum(1 for g in gts if g.has_error)) if has_gt else 1
    total_gt_saf = max(1, sum(1 for g in gts if g.has_safety_critical_error)) if has_gt else 1

    for b in budgets:
        k = max(1, int(round(n * b / 100.0)))
        sub = bundle.queue[:k]
        spot_min = sum(q.estimated_spotlight_sec for q in sub) / 60.0
        saved = max(0.0, (1.0 - spot_min / total_man_min) * 100.0)
        if has_gt:
            hits = sum(1 for q in sub if bundle.gt_by_id.get(q.image_id) and bundle.gt_by_id[q.image_id].has_error)
            saf_hits = sum(
                1
                for q in sub
                if bundle.gt_by_id.get(q.image_id) and bundle.gt_by_id[q.image_id].has_safety_critical_error
            )
            rec = round(hits / total_gt_err * 100.0, 1)
            srec = round(saf_hits / total_gt_saf * 100.0, 1)
            prec = round(hits / max(1, len(sub)) * 100.0, 1)
            lift = round((hits / total_gt_err) / max(0.01, len(sub) / n), 2)
        else:
            cap = sum(q.raw_prob for q in sub)
            rec = round(min(100.0, cap / total_prob * 100.0), 1)
            srec = rec
            prec = round(float(np.mean([q.raw_prob for q in sub])) * 100.0, 1)
            lift = round(rec / max(float(b), 1.0), 2)

        curve.append(
            {
                "budget_pct": b,
                "frames": k,
                "recall_pct": rec,
                "safety_recall_pct": srec,
                "precision_pct": prec,
                "lift": lift,
                "time_saved_pct": round(saved, 1),
                "is_ground_truth": has_gt,
            }
        )
    return curve


def domain_breakdown(bundle: DatasetBundle) -> list[dict[str, Any]]:
    buckets: dict[str, list[RankedFrameResult]] = {d: [] for d in OPERATIONAL_DOMAINS}
    for q in bundle.queue:
        f = bundle.frame_by_id[q.image_id]
        dom = assign_frame_domain(f.scene_attrs)
        buckets[dom].append(q)
    out: list[dict[str, Any]] = []
    for dom in OPERATIONAL_DOMAINS:
        items = buckets[dom]
        cnt = len(items)
        out.append(
            {
                "domain": dom,
                "frames": cnt,
                "critical_frames": sum(1 for x in items if x.priority_tier == "CRITICAL"),
                "mean_risk_score": round(float(np.mean([x.risk_score for x in items])), 1) if cnt else 0.0,
            }
        )
    return out
