"""Batch upload: synchronous ingest and background jobs with live detection."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.api.schemas.responses import UploadJob, UploadResponse
from src.workspace import get_workspace_manager

router = APIRouter(tags=["batch upload"])


@router.post("/api/batch/upload", response_model=UploadResponse, response_model_exclude_unset=True)
async def api_upload_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    mgr = get_workspace_manager()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        bundle = mgr.ingest_uploaded_batch(file.filename or "batch.xml", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "dataset_id": bundle.dataset_id,
        "label": bundle.label,
        "total_frames": len(bundle.frames),
        "live_stats": bundle.live_stats,
    }


@router.post("/api/batch/upload-job", response_model=UploadJob, response_model_exclude_unset=True)
async def api_upload_batch_job(file: UploadFile = File(...)) -> dict[str, Any]:
    """Start a background upload job (parse -> live ONNX detection -> scoring) and return its id."""
    mgr = get_workspace_manager()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    name = (file.filename or "batch.xml").lower()
    if not name.endswith((".xml", ".json", ".zip")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload .xml (CVAT 1.1), .json (BDD100K), or .zip.",
        )
    return mgr.start_upload_job(file.filename or "batch.xml", raw)


@router.get("/api/batch/jobs/{job_id}", response_model=UploadJob, response_model_exclude_unset=True)
def api_upload_job_status(job_id: str) -> dict[str, Any]:
    job = get_workspace_manager().get_upload_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Upload job not found.")
    return job
