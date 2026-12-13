"""Dataset registry, active dataset switch and the workspace summary (KPIs, budget curve)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from src.api.schemas import SwitchDatasetRequest
from src.api.schemas.responses import DatasetListResponse, SwitchDatasetResponse, WorkspaceSummaryResponse
from src.config import BDD100K_CLASSES
from src.workspace import (
    ALL_12_DETECTOR_SPECS,
    TEAM_6CLASS_NAMES,
    get_workspace_manager,
    reports,
)

router = APIRouter(tags=["datasets"])


@router.get("/api/datasets", response_model=DatasetListResponse, response_model_exclude_unset=True)
def api_list_datasets() -> dict[str, Any]:
    mgr = get_workspace_manager()
    return {
        "active_dataset_id": mgr.active_dataset_id,
        "datasets": mgr.list_datasets(),
    }


@router.post("/api/datasets/switch", response_model=SwitchDatasetResponse, response_model_exclude_unset=True)
def api_switch_dataset(req: SwitchDatasetRequest) -> dict[str, Any]:
    mgr = get_workspace_manager()
    try:
        b = mgr.switch_dataset(req.dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "ok": True,
        "active_dataset_id": b.dataset_id,
        "label": b.label,
        "total_frames": len(b.frames),
    }


@router.get("/api/workspace/summary", response_model=WorkspaceSummaryResponse, response_model_exclude_unset=True)
def api_workspace_summary(
    slice_mode: str = Query("top_pct"),
    budget_pct: float = Query(20.0, ge=1.0, le=100.0),
    min_risk_score: float = Query(50.0, ge=0.0, le=100.0),
) -> dict[str, Any]:
    mgr = get_workspace_manager()
    b = mgr.active()
    sliced, eff_pct, stop_info = b.resolve_slice_items(
        slice_mode=slice_mode, budget_pct=budget_pct, min_risk_score=min_risk_score
    )
    annotators = sorted({f.scene_attrs.annotator_id for f in b.frames if f.scene_attrs.annotator_id})
    present_classes = sorted(set(TEAM_6CLASS_NAMES) | {a.category for f in b.frames for a in f.annotations})

    # If ground truth exists on benchmark dataset, also compute exact GT recall at effective budget
    gt_metrics: dict[str, Any] | None = None
    if b.ground_truths and len(b.ground_truths) == len(b.frames):
        total_err = max(1, sum(1 for g in b.ground_truths if g.has_error))
        total_saf = max(1, sum(1 for g in b.ground_truths if g.has_safety_critical_error))
        hits = sum(1 for q in sliced if b.gt_by_id.get(q.image_id) and b.gt_by_id[q.image_id].has_error)
        saf_hits = sum(
            1 for q in sliced if b.gt_by_id.get(q.image_id) and b.gt_by_id[q.image_id].has_safety_critical_error
        )
        frac = max(0.01, len(sliced) / max(1, len(b.frames)))
        gt_metrics = {
            "recall_pct": round(hits / total_err * 100.0, 1),
            "safety_recall_pct": round(saf_hits / total_saf * 100.0, 1),
            "precision_pct": round(hits / max(1, len(sliced)) * 100.0, 1),
            "lift": round((hits / total_err) / frac, 2),
        }

    return {
        "dataset": {
            "dataset_id": b.dataset_id,
            "label": b.label,
            "description": b.description,
            "total_frames": len(b.frames),
            "has_ground_truth": bool(b.ground_truths),
            "classes": present_classes,
            "all_bdd100k_classes": BDD100K_CLASSES,
            "annotators": annotators,
        },
        "slice": {
            "slice_mode": slice_mode,
            "effective_budget_pct": eff_pct,
            "frames_in_slice": len(sliced),
            "stop_summary": stop_info,
            "ground_truth_metrics": gt_metrics,
        },
        "progress": {
            "edited_frames_count": len(b.edited_frames),
            "verified_frames_count": len(b.verified_frames),
            "decisions_count": len(b.decisions),
            "dismissed_patterns_count": len(b.dismissed_patterns),
            "active_learning": b.last_al_meta,
        },
        "detectors_catalog": ALL_12_DETECTOR_SPECS,
        "detector_audit": reports.detector_audit(b, active_budget_pct=eff_pct),
        "budget_curve": reports.budget_curve(b),
        "domain_breakdown": reports.domain_breakdown(b),
    }
