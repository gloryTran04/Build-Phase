"""FastAPI application server for SpotlightQC v2.0 (M13 Production Web App)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
from typing import Any
import zipfile

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    CVATConnectRequest,
    CVATPullJobRequest,
    CVATPushIssuesRequest,
    FeedbackRequest,
    SmartFixRequest,
    SwitchDatasetRequest,
    UpdateAnnotationsRequest,
)
from src.api.state import (
    ALL_12_DETECTOR_SPECS,
    TEAM_6CLASS_NAMES,
    DatasetBundle,
    get_workspace_manager,
)
from src.config import BDD100K_CLASSES, PROJECT_ROOT
from src.cvat_bridge.client import export_frames_to_cvat_xml
from src.cvat_bridge.live_sync import (
    CVATConnectionConfig,
    pull_cvat_job_as_frames,
    push_suspect_issues_to_cvat,
    test_cvat_connection,
)
from src.data.bdd100k_parser import save_frames_to_bdd100k_json
from src.evaluation.metrics import evaluate_ranking_metrics
from src.schemas import BBoxAnnotation
from src.signals.cccl_confident_learning import _consolidate_predictions
from src.signals.domain_adaptation import assign_frame_domain

app = FastAPI(
    title="SpotlightQC v2.0 — Dataset QA & Annotation Triage API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _serialize_frame_detail(bundle: DatasetBundle, image_id: str) -> dict[str, Any]:
    if image_id not in bundle.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    frame = bundle.frame_by_id[image_id]
    q_item = bundle.queue_by_id[image_id]
    sa = frame.scene_attrs
    dom = assign_frame_domain(sa)

    c_preds = _consolidate_predictions(frame.predictions) if frame.predictions else []
    pred_out = [
        {
            "pred_id": p_idx,
            "category": p.category,
            "bbox": [round(float(v), 2) for v in p.bbox[:4]],
            "confidence": round(float(p.confidence), 3),
            "votes": int(round(float(p.votes))),
            "source": "sahi+full" if p.dual_scale else "full",
        }
        for p_idx, p in enumerate(c_preds, start=1)
        if p.confidence >= 0.32
    ]

    reasons_out = []
    for idx, r in enumerate(q_item.reasons):
        reasons_out.append(
            {
                "index": idx,
                "issue_type": r.issue_type,
                "severity": r.severity,
                "risk_contribution": round(float(r.risk_contribution), 2),
                "bbox_hint": [round(float(v), 2) for v in r.bbox_hint[:4]]
                if r.bbox_hint
                else None,
                "annotation_id": r.annotation_id,
                "target_class": r.target_class,
                "pattern_key": r.pattern_key,
                "message_vi": r.message_vi,
                "smart_fix": bundle.suggest_fix_for_reason(frame, r),
            }
        )

    gt_obj = bundle.gt_by_id.get(image_id)
    return {
        "dataset_id": bundle.dataset_id,
        "image_id": frame.image_id,
        "cvat_frame": frame.cvat_frame,
        "width": frame.width,
        "height": frame.height,
        "image_url": f"/api/images/{frame.image_id}?dataset_id={bundle.dataset_id}",
        "cvat_url": q_item.cvat_url,
        "rank": q_item.rank,
        "total_frames": len(bundle.queue),
        "risk_score": round(float(q_item.risk_score), 2),
        "priority_tier": q_item.priority_tier,
        "domain": dom,
        "is_edited": image_id in bundle.edited_frames,
        "is_verified": image_id in bundle.verified_frames,
        "reviewer_verdict": bundle.decisions.get(image_id),
        "has_ground_truth_error": gt_obj.has_error if gt_obj else None,
        "scene_attrs": {
            "weather": sa.weather,
            "scene": sa.scene,
            "timeofday": sa.timeofday,
            "brightness": round(float(sa.brightness), 1),
            "glare_ratio": round(float(sa.glare_ratio), 4),
            "blur_score": round(float(sa.blur_score), 1),
            "annotator_id": sa.annotator_id,
            "annotation_time_sec": round(float(sa.annotation_time_sec), 1),
        },
        "annotations": [
            {
                "ann_id": a.ann_id,
                "category": a.category,
                "bbox": [round(float(v), 2) for v in a.bbox[:4]],
                "occluded": bool(a.occluded),
                "truncated": bool(a.truncated),
            }
            for a in frame.annotations
        ],
        "consensus_predictions": pred_out,
        "reasons": reasons_out,
    }


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    mgr = get_workspace_manager()
    b = mgr.active()
    return {
        "ok": True,
        "active_dataset_id": b.dataset_id,
        "total_frames": len(b.frames),
        "edited_frames": len(b.edited_frames),
    }


@app.get("/api/datasets")
def api_list_datasets() -> dict[str, Any]:
    mgr = get_workspace_manager()
    return {
        "active_dataset_id": mgr.active_dataset_id,
        "datasets": mgr.list_datasets(),
    }


@app.post("/api/datasets/switch")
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


@app.get("/api/workspace/summary")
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
    present_classes = sorted(
        set(TEAM_6CLASS_NAMES)
        | {a.category for f in b.frames for a in f.annotations}
    )

    # If ground truth exists on benchmark dataset, also compute exact GT recall at effective budget
    gt_metrics: dict[str, Any] | None = None
    if b.ground_truths and len(b.ground_truths) == len(b.frames):
        total_err = max(1, sum(1 for g in b.ground_truths if g.has_error))
        total_saf = max(1, sum(1 for g in b.ground_truths if g.has_safety_critical_error))
        hits = sum(
            1 for q in sliced if b.gt_by_id.get(q.image_id) and b.gt_by_id[q.image_id].has_error
        )
        saf_hits = sum(
            1
            for q in sliced
            if b.gt_by_id.get(q.image_id) and b.gt_by_id[q.image_id].has_safety_critical_error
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
        "detector_audit": b.compute_detector_audit(active_budget_pct=eff_pct),
        "budget_curve": b.compute_multi_budget_curve(),
        "domain_breakdown": b.compute_domain_breakdown(),
    }


@app.get("/api/frames")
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


@app.get("/api/frames/{image_id}")
def api_get_frame_detail(image_id: str) -> dict[str, Any]:
    b = get_workspace_manager().active()
    return _serialize_frame_detail(b, image_id)


@app.get("/api/images/{image_id}")
def api_get_image(image_id: str, dataset_id: str | None = Query(None)) -> Response:
    mgr = get_workspace_manager()
    b = mgr.datasets.get(dataset_id) if dataset_id and dataset_id in mgr.datasets else mgr.active()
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


@app.put("/api/frames/{image_id}/annotations")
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
        "frame": _serialize_frame_detail(b, image_id),
    }


@app.post("/api/frames/{image_id}/smart-fix")
def api_smart_fix_frame(image_id: str, req: SmartFixRequest) -> dict[str, Any]:
    b = get_workspace_manager().active()
    if image_id not in b.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    rescore_info = b.apply_smart_fix(
        image_id=image_id, reason_index=req.reason_index, budget_pct=req.budget_pct
    )
    return {
        "ok": True,
        "rescore": rescore_info,
        "frame": _serialize_frame_detail(b, image_id),
    }


@app.post("/api/frames/{image_id}/reset")
def api_reset_frame(image_id: str, budget_pct: float = Query(20.0)) -> dict[str, Any]:
    b = get_workspace_manager().active()
    if image_id not in b.frame_by_id:
        raise HTTPException(status_code=404, detail=f"Frame '{image_id}' not found.")
    rescore_info = b.reset_frame_to_original(image_id=image_id, budget_pct=budget_pct)
    return {
        "ok": True,
        "rescore": rescore_info,
        "frame": _serialize_frame_detail(b, image_id),
    }


@app.post("/api/frames/{image_id}/feedback")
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
        "frame": _serialize_frame_detail(b, image_id),
    }


@app.get("/api/prelabel-diff")
def api_prelabel_diff(limit: int = Query(120, ge=1, le=500)) -> dict[str, Any]:
    b = get_workspace_manager().active()
    diff_codes = {"ACCIDENTAL_DELETION", "RUBBER_STAMP_SUBMISSION", "CLASS_CONFUSION"}
    rows: list[dict[str, Any]] = []
    for q in b.queue:
        matched = [
            r
            for r in q.reasons
            if r.issue_type in diff_codes
            and (r.pattern_key.startswith("DIFF_") or r.issue_type != "CLASS_CONFUSION")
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


@app.post("/api/batch/upload")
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
    }


@app.post("/api/cvat/connect")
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


@app.post("/api/cvat/pull-job")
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


@app.post("/api/cvat/push-issues")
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


@app.get("/api/export/{fmt}")
def api_export_dataset(
    fmt: str,
    scope: str = Query("all"),  # "all" | "slice" | "edited"
    slice_mode: str = Query("top_pct"),
    budget_pct: float = Query(20.0, ge=1.0, le=100.0),
) -> Response:
    b = get_workspace_manager().active()
    sliced, _, _ = b.resolve_slice_items(slice_mode=slice_mode, budget_pct=budget_pct)

    if scope == "edited":
        target_ids = set(b.edited_frames)
        frames = [f for f in b.frames if f.image_id in target_ids] or list(b.frames[:1])
    elif scope == "slice":
        slice_ids = {q.image_id for q in sliced}
        frames = [f for f in b.frames if f.image_id in slice_ids]
    else:
        frames = list(b.frames)

    if fmt == "bdd100k_json":
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_p = Path(tf.name)
        save_frames_to_bdd100k_json(frames, tmp_p)
        content = tmp_p.read_bytes()
        tmp_p.unlink(missing_ok=True)
        return Response(
            content=content,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_{scope}_cleaned.json"'
            },
        )

    if fmt == "cvat_xml":
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
            tmp_p = Path(tf.name)
        export_frames_to_cvat_xml(frames, tmp_p)
        content = tmp_p.read_bytes()
        tmp_p.unlink(missing_ok=True)
        return Response(
            content=content,
            media_type="application/xml",
            headers={
                "Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_{scope}_cvat11.xml"'
            },
        )

    if fmt == "yolo_zip":
        cls_list = TEAM_6CLASS_NAMES
        cls_to_id = {c: i for i, c in enumerate(cls_list)}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("classes.txt", "\n".join(cls_list) + "\n")
            zf.writestr(
                "data.yaml",
                f"nc: {len(cls_list)}\nnames: {json.dumps(cls_list)}\n",
            )
            for f in frames:
                lines: list[str] = []
                for a in f.annotations:
                    cid = cls_to_id.get(a.category)
                    if cid is None:
                        continue
                    x1, y1, x2, y2 = a.bbox
                    cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, f.width)))
                    cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / max(1, f.height)))
                    bw = max(0.0, min(1.0, (x2 - x1) / max(1, f.width)))
                    bh = max(0.0, min(1.0, (y2 - y1) / max(1, f.height)))
                    lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                zf.writestr(f"labels/{Path(f.image_id).stem}.txt", "\n".join(lines))
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_{scope}_yolo.zip"'
            },
        )

    if fmt == "triage_csv":
        target_q = sliced if scope == "slice" else b.queue
        s_buf = io.StringIO()
        writer = csv.writer(s_buf)
        writer.writerow(
            [
                "rank",
                "image_id",
                "cvat_frame",
                "risk_score",
                "priority_tier",
                "domain",
                "annotator_id",
                "is_edited",
                "issue_types",
                "top_explanation",
            ]
        )
        for q in target_q:
            f = b.frame_by_id[q.image_id]
            writer.writerow(
                [
                    q.rank,
                    q.image_id,
                    q.cvat_frame,
                    q.risk_score,
                    q.priority_tier,
                    assign_frame_domain(f.scene_attrs),
                    f.scene_attrs.annotator_id,
                    q.image_id in b.edited_frames,
                    "|".join(dict.fromkeys(r.issue_type for r in q.reasons)),
                    q.reasons[0].message_vi if q.reasons else "",
                ]
            )
        return Response(
            content=s_buf.getvalue().encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_triage_queue.csv"'
            },
        )

    raise HTTPException(status_code=400, detail=f"Unsupported export format '{fmt}'.")


# Serve compiled React frontend bundle (`web/dist`) on single port when built
WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"
if (WEB_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST_DIR / "assets")), name="web_assets")


@app.get("/{full_path:path}")
def serve_spa_fallback(full_path: str) -> Response:
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    index_html = WEB_DIST_DIR / "index.html"
    if index_html.exists():
        cand = WEB_DIST_DIR / full_path
        if full_path and cand.is_file():
            return FileResponse(cand)
        return FileResponse(index_html)
    return Response(
        content="SpotlightQC API is running. Build `web/` (`npm run build`) to serve UI at root.",
        media_type="text/plain",
    )
