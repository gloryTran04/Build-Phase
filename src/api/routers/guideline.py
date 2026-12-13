"""Annotation guideline profiles: presets, apply, and .docx parsing."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.api.schemas import GuidelineApplyRequest
from src.api.schemas.responses import GuidelineApplyResponse, GuidelineDocxResponse, GuidelineStateResponse
from src.workspace import get_workspace_manager

router = APIRouter(tags=["guideline"])


@router.get("/api/guideline", response_model=GuidelineStateResponse, response_model_exclude_unset=True)
def api_guideline_state() -> dict[str, Any]:
    """Active annotation-guideline profile, built-in presets, and fields this engine ignores."""
    return get_workspace_manager().guideline_state()


@router.post("/api/guideline/apply", response_model=GuidelineApplyResponse, response_model_exclude_unset=True)
def api_guideline_apply(req: GuidelineApplyRequest) -> dict[str, Any]:
    """Apply a guideline profile (``{"profile": {...}}``, or ``{"profile": null}`` to reset) and rescore."""
    mgr = get_workspace_manager()
    t0 = time.time()
    try:
        bundle = mgr.apply_guideline(req.profile)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid guideline profile: {exc}") from exc
    state = mgr.guideline_state()
    state.update(
        {
            "ok": True,
            "dataset_id": bundle.dataset_id,
            "total_frames": len(bundle.frames),
            "flagged_frames": sum(1 for q in bundle.queue if q.reasons),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    )
    return state


@router.post("/api/guideline/parse-docx", response_model=GuidelineDocxResponse, response_model_exclude_unset=True)
async def api_guideline_parse_docx(file: UploadFile = File(...)) -> dict[str, Any]:
    """Extract a 2D BBox guideline profile from a .docx (Bounding Box section only)."""
    from src.guideline import parse_guideline_docx, unmapped_fields

    raw = await file.read()
    if not raw or not (file.filename or "").lower().endswith(".docx"):
        raise HTTPException(status_code=400, detail="Upload a non-empty .docx guideline file.")
    try:
        profile, report = parse_guideline_docx(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read .docx: {exc}") from exc
    report["source_name"] = file.filename
    profile.name = f"Imported: {file.filename}"
    return {"profile": profile.to_dict(), "report": report, "unmapped_fields": unmapped_fields(profile)}
