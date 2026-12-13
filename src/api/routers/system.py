"""Health and live-detector status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from src.api.schemas.responses import HealthResponse, InferenceStatusResponse
from src.workspace import get_workspace_manager

router = APIRouter(tags=["system"])


@router.get("/api/health", response_model=HealthResponse, response_model_exclude_unset=True)
def api_health() -> dict[str, Any]:
    mgr = get_workspace_manager()
    b = mgr.active()
    return {
        "ok": True,
        "active_dataset_id": b.dataset_id,
        "total_frames": len(b.frames),
        "edited_frames": len(b.edited_frames),
    }


@router.get("/api/inference/status", response_model=InferenceStatusResponse, response_model_exclude_unset=True)
def api_inference_status() -> dict[str, Any]:
    """Which live detector (if any) will score new uploaded images."""
    from src.inference.onnx_detector import resolve_live_model_path

    mgr = get_workspace_manager()
    inf_cfg = mgr.config.get("inference") or {}
    path = resolve_live_model_path(mgr.config)
    try:
        import onnxruntime  # noqa: F401

        ort_ok = True
    except ImportError:
        ort_ok = False
    return {
        "enabled": bool(inf_cfg.get("enabled", True)) and path is not None and ort_ok,
        "model": path.name if path else None,
        "onnxruntime": ort_ok,
        "hflip_tta": bool(inf_cfg.get("hflip_tta", True)),
        "conf_thresh": float(inf_cfg.get("conf_thresh", 0.25)),
        "max_images_per_upload": int(inf_cfg.get("max_images_per_upload", 500)),
    }
