"""CVAT integration: connection test, job pull and issue push."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    CVATConnectRequest,
    CVATPullJobRequest,
    CVATPushIssuesRequest,
)
from src.api.schemas.responses import CVATConnectResponse, CVATPullResponse, CVATPushResponse
from src.cvat_bridge.live_sync import (
    CVATConnectionConfig,
    pull_cvat_job_as_frames,
    push_suspect_issues_to_cvat,
    test_cvat_connection,
)
from src.workspace import get_workspace_manager

router = APIRouter(tags=["cvat"])


@router.post("/api/cvat/connect", response_model=CVATConnectResponse, response_model_exclude_unset=True)
def api_cvat_connect(req: CVATConnectRequest) -> dict[str, Any]:
    conn = CVATConnectionConfig(
        base_url=req.base_url,
        username=req.username,
        password=req.password,
        api_token=req.api_token,
    )
    try:
        return test_cvat_connection(conn)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CVAT connection failed: {exc}") from exc


@router.post("/api/cvat/pull-job", response_model=CVATPullResponse, response_model_exclude_unset=True)
def api_cvat_pull_job(req: CVATPullJobRequest) -> dict[str, Any]:
    conn = CVATConnectionConfig(
        base_url=req.base_url,
        username=req.username,
        password=req.password,
        api_token=req.api_token,
    )
    try:
        frames, existing_issues = pull_cvat_job_as_frames(
            conn=conn,
            task_id=req.task_id,
            job_id=req.job_id,
            download_missing_images=req.download_missing_images,
        )
        bundle = get_workspace_manager().register_cvat_pulled_bundle(
            task_id=req.task_id, job_id=req.job_id, base_url=req.base_url, frames=frames
        )
        return {
            "ok": True,
            "dataset_id": bundle.dataset_id,
            "total_frames": len(bundle.frames),
            "existing_cvat_issues": len(existing_issues),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CVAT pull failed: {exc}") from exc


@router.post("/api/cvat/push-issues", response_model=CVATPushResponse, response_model_exclude_unset=True)
def api_cvat_push_issues(req: CVATPushIssuesRequest) -> dict[str, Any]:
    b = get_workspace_manager().active()
    sliced, _, _ = b.resolve_slice_items(
        slice_mode="top_pct", budget_pct=req.budget_pct, min_risk_score=req.min_risk_score
    )
    conn = CVATConnectionConfig(
        base_url=req.base_url,
        username=req.username,
        password=req.password,
        api_token=req.api_token,
    )
    try:
        return push_suspect_issues_to_cvat(
            conn=conn,
            job_id=req.job_id,
            queue_items=sliced,
            min_risk_score=req.min_risk_score,
            include_severities=set(req.severities),
            max_issues_per_frame=req.max_issues_per_frame,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CVAT issue push failed: {exc}") from exc
