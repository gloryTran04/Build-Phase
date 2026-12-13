"""Review queue, frame detail, images and reviewer actions (edit, smart fix, reset, feedback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from src.api.schemas import (
    FeedbackRequest,
    SmartFixRequest,
    UpdateAnnotationsRequest,
)
from src.api.schemas.responses import (
    FeedbackResponse,
    FrameDetail,
    FrameEditResponse,
    FrameListResponse,
    PrelabelDiffResponse,
)
from src.api.serializers import serialize_frame_detail
from src.config import PROJECT_ROOT
from src.schemas import BBoxAnnotation
from src.signals.domain_adaptation import assign_frame_domain
from src.workspace import get_workspace_manager

router = APIRouter(tags=["frames"])


@router.get("/api/frames", response_model=FrameListResponse, response_model_exclude_unset=True)
def api_list_frames(
    slice_mode: str = Query("top_pct"),
    budget_pct: float = Query(20.0, ge=1.0, le=100.0),
    min_risk_score: float = Query(50.0, ge=0.0, le=100.0),
    detectors: str = Query(""),
    domain: str = Query(""),
    tier: str = Query(""),
    annotator: str = Query(""),
    only_edited: bool = Query(False),
    search: str = Query(""),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    mgr = get_workspace_manager()
    b = mgr.active()
    sliced, eff_pct, _ = b.resolve_slice_items(
        slice_mode=slice_mode, budget_pct=budget_pct, min_risk_score=min_risk_score
    )

    det_filter = {d.strip() for d in detectors.split(",") if d.strip()}
    q_str = search.strip().lower()

    filtered = []
    for item in sliced:
        f = b.frame_by_id[item.image_id]
        sa = f.scene_attrs
        f_dom = assign_frame_domain(sa)
        if domain and f_dom != domain:
            continue
        if tier and item.priority_tier != tier:
            continue
        if annotator and sa.annotator_id != annotator:
            continue
        if only_edited and item.image_id not in b.edited_frames:
            continue
        if det_filter:
            item_codes = {r.issue_type for r in item.reasons}
            if not (item_codes & det_filter):
                continue
        if q_str:
            hay = f"{item.image_id} f{item.cvat_frame} {sa.weather} {sa.timeofday} {sa.annotator_id}".lower()
            if q_str not in hay and not any(q_str in a.category.lower() for a in f.annotations):
                continue
        filtered.append(
            {
                "rank": item.rank,
                "image_id": item.image_id,
                "cvat_frame": item.cvat_frame,
                "risk_score": round(float(item.risk_score), 2),
                "priority_tier": item.priority_tier,
                "domain": f_dom,
                "weather": sa.weather,
                "timeofday": sa.timeofday,
                "annotator_id": sa.annotator_id,
                "box_count": len(f.annotations),
                "issue_count": len(item.reasons),
                "issue_types": list(dict.fromkeys(r.issue_type for r in item.reasons)),
                "top_message_vi": item.reasons[0].message_vi if item.reasons else "Khung hình sạch",
                "top_message_en": (item.reasons[0].message_en or item.reasons[0].message_vi)
                if item.reasons
                else "Clean frame",
                "is_edited": item.image_id in b.edited_frames,
                "is_verified": item.image_id in b.verified_frames,
                "reviewer_verdict": b.decisions.get(item.image_id),
            }
        )

    total_filtered = len(filtered)
    start = (page - 1) * page_size
    page_items = filtered[start : start + page_size]

    return {
        "dataset_id": b.dataset_id,
        "effective_budget_pct": eff_pct,
        "total_in_slice": len(sliced),
        "total_filtered": total_filtered,
        "page": page,
        "page_size": page_size,
        "items": page_items,
    }


@router.get("/api/frames/{image_id}", response_model=FrameDetail, response_model_exclude_unset=True)
def api_get_frame_detail(image_id: str) -> dict[str, Any]:
    b = get_workspace_manager().active()
    return serialize_frame_detail(b, image_id)


@router.get(
    "/api/images/{image_id}",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}, "image/png": {}, "image/svg+xml": {}}}},
)
def api_get_image(image_id: str, dataset_id: str | None = Query(None)) -> Response:
    mgr = get_workspace_manager()
    b = mgr.datasets[dataset_id] if dataset_id and dataset_id in mgr.datasets else mgr.active()
    frame = b.frame_by_id.get(image_id)
    if frame and frame.image_path and Path(frame.image_path).exists():
        return FileResponse(
            frame.image_path,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    # Fallback search in standard local folders
    for folder in [
        PROJECT_ROOT / "data" / "images_subset_2k",
        PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "val",
        PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "test",
        PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "train",
    ]:
        cand = folder / image_id
        if cand.exists():
            return FileResponse(cand, headers={"Cache-Control": "public, max-age=3600"})

    # Clean neutral grid SVG fallback when XML-only file uploaded without image binaries
    w = frame.width if frame else 1280
    h = frame.height if frame else 720
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="{w}" height="{h}" fill="#121216"/>'
        f'<text x="40" y="60" fill="#71717a" font-family="monospace" font-size="20">'
        f"{image_id} ({w}x{h} — XML/JSON geometry view, upload image zip to view pixels)</text></svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@router.put("/api/frames/{image_id}/annotations", response_model=FrameEditResponse, response_model_exclude_unset=True)
def api_update_annotations(image_id: str, req: UpdateAnnotationsRequest) -> dict[str, Any]:
    b = get_workspace_manager().active()
    if image_id not in b.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    frame = b.frame_by_id[image_id]
    new_anns: list[BBoxAnnotation] = []
    for item in req.annotations:
        x1, y1, x2, y2 = [float(v) for v in item.bbox]
        lx1 = max(0.0, min(float(frame.width), min(x1, x2)))
        ly1 = max(0.0, min(float(frame.height), min(y1, y2)))
        lx2 = max(0.0, min(float(frame.width), max(x1, x2)))
        ly2 = max(0.0, min(float(frame.height), max(y1, y2)))
        if lx2 - lx1 < 2.0 or ly2 - ly1 < 2.0:
            continue
        new_anns.append(
            BBoxAnnotation(
                ann_id=int(item.ann_id),
                category=str(item.category),
                bbox=[round(lx1, 2), round(ly1, 2), round(lx2, 2), round(ly2, 2)],
                occluded=bool(item.occluded),
                truncated=bool(item.truncated),
            )
        )

    rescore_info = b.rescore_single_frame(
        image_id=image_id,
        new_annotations=new_anns,
        mark_verified=req.mark_frame_verified,
        budget_pct=req.budget_pct,
    )
    return {
        "ok": True,
        "rescore": rescore_info,
        "frame": serialize_frame_detail(b, image_id),
    }


@router.post("/api/frames/{image_id}/smart-fix", response_model=FrameEditResponse, response_model_exclude_unset=True)
def api_smart_fix_frame(image_id: str, req: SmartFixRequest) -> dict[str, Any]:
    b = get_workspace_manager().active()
    if image_id not in b.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    rescore_info = b.apply_smart_fix(image_id=image_id, reason_index=req.reason_index, budget_pct=req.budget_pct)
    return {
        "ok": True,
        "rescore": rescore_info,
        "frame": serialize_frame_detail(b, image_id),
    }


@router.post("/api/frames/{image_id}/reset", response_model=FrameEditResponse, response_model_exclude_unset=True)
def api_reset_frame(image_id: str, budget_pct: float = Query(20.0)) -> dict[str, Any]:
    b = get_workspace_manager().active()
    if image_id not in b.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    rescore_info = b.reset_frame_to_original(image_id=image_id, budget_pct=budget_pct)
    return {
        "ok": True,
        "rescore": rescore_info,
        "frame": serialize_frame_detail(b, image_id),
    }


@router.post("/api/frames/{image_id}/feedback", response_model=FeedbackResponse, response_model_exclude_unset=True)
def api_record_feedback(image_id: str, req: FeedbackRequest) -> dict[str, Any]:
    b = get_workspace_manager().active()
    if image_id not in b.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    al_meta = b.record_feedback(
        image_id=image_id,
        verdict=req.verdict,
        dismiss_pattern_key=req.dismiss_pattern_key,
        budget_pct=req.budget_pct,
    )
    return {
        "ok": True,
        "active_learning": al_meta,
        "frame": serialize_frame_detail(b, image_id),
    }


@router.get("/api/prelabel-diff", response_model=PrelabelDiffResponse, response_model_exclude_unset=True)
def api_prelabel_diff(limit: int = Query(120, ge=1, le=500)) -> dict[str, Any]:
    b = get_workspace_manager().active()
    diff_codes = {"ACCIDENTAL_DELETION", "RUBBER_STAMP_SUBMISSION", "CLASS_CONFUSION"}
    rows: list[dict[str, Any]] = []
    for q in b.queue:
        matched = [
            r
            for r in q.reasons
            if r.issue_type in diff_codes and (r.pattern_key.startswith("DIFF_") or r.issue_type != "CLASS_CONFUSION")
        ]
        if not matched:
            continue
        f = b.frame_by_id[q.image_id]
        rows.append(
            {
                "rank": q.rank,
                "image_id": q.image_id,
                "cvat_frame": q.cvat_frame,
                "risk_score": round(float(q.risk_score), 2),
                "priority_tier": q.priority_tier,
                "annotator_id": f.scene_attrs.annotator_id,
                "prelabel_box_count": len(b.prelabel_by_id.get(q.image_id, [])),
                "submitted_box_count": len(f.annotations),
                "issues": [
                    {
                        "issue_type": r.issue_type,
                        "severity": r.severity,
                        "target_class": r.target_class,
                        "bbox_hint": r.bbox_hint,
                        "message_vi": r.message_vi,
                        "message_en": r.message_en,
                    }
                    for r in matched
                ],
            }
        )
        if len(rows) >= limit:
            break
    return {
        "dataset_id": b.dataset_id,
        "total_flagged": len(rows),
        "items": rows,
    }
