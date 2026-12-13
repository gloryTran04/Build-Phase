"""Dataset export in BDD100K JSON, CVAT XML, YOLO and CSV queue formats."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from src.cvat_bridge.client import export_frames_to_cvat_xml
from src.data.bdd100k_parser import save_frames_to_bdd100k_json
from src.signals.domain_adaptation import assign_frame_domain
from src.workspace import (
    TEAM_6CLASS_NAMES,
    get_workspace_manager,
)

router = APIRouter(tags=["export"])


@router.get(
    "/api/export/{fmt}",
    response_class=Response,
    responses={
        200: {
            "description": "bdd100k_json, cvat_xml, yolo_zip or triage_csv file download",
            "content": {"application/json": {}, "application/xml": {}, "application/zip": {}, "text/csv": {}},
        }
    },
)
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
            headers={"Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_{scope}_cleaned.json"'},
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
            headers={"Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_{scope}_cvat11.xml"'},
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
            headers={"Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_{scope}_yolo.zip"'},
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
            headers={"Content-Disposition": f'attachment; filename="spotlightqc_{b.dataset_id}_triage_queue.csv"'},
        )

    raise HTTPException(status_code=400, detail=f"Unsupported export format '{fmt}'.")
