"""Live CVAT Integration: Upload Real Data, Pull Job Frames/Labels, Audit with CCCL, Push CVAT Issues."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator
import zipfile

from PIL import Image

from src.config import BDD100K_CLASSES, PROJECT_ROOT
from src.cvat_bridge.client import export_frames_to_cvat_xml
from src.data.bdd100k_parser import CATEGORY_ALIASES, compute_image_optical_stats
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import build_cvat_deep_link, build_ranked_review_queue
from src.schemas import (
    BBoxAnnotation,
    FrameRecord,
    ModelPrediction,
    RankedFrameResult,
    SceneAttributes,
    SuspectRegion,
)
from src.signals.extractor import extract_batch_signals

BDD100K_HEX_COLORS: dict[str, str] = {
    "pedestrian": "#ff3b30",
    "rider": "#ff9500",
    "car": "#00d4ff",
    "truck": "#34c759",
    "bus": "#ffd60a",
    "train": "#ffffff",
    "motorcycle": "#ff2d55",
    "bicycle": "#af52de",
    "traffic light": "#5ac8fa",
    "traffic sign": "#d2a679",
}


@dataclass
class CVATConnectionConfig:
    """Connection credentials for a live CVAT server (app.cvat.ai / self-hosted)."""

    base_url: str
    username: str = ""
    password: str = ""
    api_token: str = ""

    @property
    def clean_url(self) -> str:
        return self.base_url.strip().rstrip("/")


def build_cvat_label_specs() -> list[Any]:
    """Construct CVAT PatchedLabelRequest specs for all 10 BDD100K classes."""
    from cvat_sdk.api_client import models

    specs = []
    for cls_name in BDD100K_CLASSES:
        specs.append(
            models.PatchedLabelRequest(
                name=cls_name,
                color=BDD100K_HEX_COLORS.get(cls_name, "#00ff88"),
                attributes=[
                    models.AttributeRequest(
                        name="occluded",
                        mutable=True,
                        input_type=models.InputTypeEnum("checkbox"),
                        values=["false", "true"],
                        default_value="false",
                    ),
                    models.AttributeRequest(
                        name="truncated",
                        mutable=True,
                        input_type=models.InputTypeEnum("checkbox"),
                        values=["false", "true"],
                        default_value="false",
                    ),
                ],
            )
        )
    return specs


@contextmanager
def connect_cvat_client(conn: CVATConnectionConfig) -> Iterator[Any]:
    """Open an authenticated cvat_sdk Client using Personal Access Token or Username/Password."""
    from cvat_sdk import make_client

    tok = conn.api_token.strip()
    user = conn.username.strip()
    pwd = conn.password
    if tok:
        client = make_client(host=conn.clean_url, access_token=tok)
    elif user and pwd:
        client = make_client(host=conn.clean_url, credentials=(user, pwd))
    else:
        raise ValueError("Cần nhập CVAT API Token hoặc Username + Password để kết nối CVAT.")
    try:
        yield client
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()


def test_cvat_connection(conn: CVATConnectionConfig, max_tasks: int = 15) -> dict[str, Any]:
    """Verify CVAT credentials and return accessible Tasks & Jobs."""
    with connect_cvat_client(conn) as client:
        tasks = list(client.tasks.list())[:max_tasks]
        task_summaries = []
        for t in tasks:
            jobs = t.get_jobs()
            task_summaries.append(
                {
                    "task_id": int(t.id),
                    "name": str(t.name),
                    "size": int(getattr(t, "size", 0) or 0),
                    "job_ids": [int(j.id) for j in jobs],
                }
            )
    return {"ok": True, "url": conn.clean_url, "tasks": task_summaries}


def _strip_scene_tags_in_xml(xml_path: Path) -> None:
    """Remove scene <tag> elements not registered in CVAT's 10-class task label schema."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    for img_el in root.findall(".//image"):
        for tag_el in list(img_el.findall("tag")):
            img_el.remove(tag_el)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def create_cvat_task_with_real_data(
    conn: CVATConnectionConfig,
    task_name: str,
    frames_with_images: list[FrameRecord],
    upload_annotations: bool = True,
) -> dict[str, Any]:
    """Create a real CVAT Task, upload real .jpg/.png images, and optionally import annotations."""
    from cvat_sdk.api_client import models

    valid_frames = [
        f for f in frames_with_images if f.image_path and Path(f.image_path).exists()
    ]
    if not valid_frames:
        raise ValueError("Không tìm thấy file ảnh thật nào trên ổ đĩa để đẩy lên CVAT.")

    # Re-index cvat_frame 0..N-1 in exact upload order so frame numbers match CVAT 1:1
    ordered_frames: list[FrameRecord] = []
    resources: list[Path] = []
    for idx, f in enumerate(valid_frames):
        p = Path(str(f.image_path))
        resources.append(p)
        ordered_frames.append(
            FrameRecord(
                image_id=p.name,
                cvat_frame=idx,
                width=f.width,
                height=f.height,
                image_path=str(p),
                scene_attrs=f.scene_attrs,
                annotations=list(f.annotations),
                predictions=list(f.predictions),
            )
        )

    spec = models.TaskWriteRequest(name=task_name, labels=build_cvat_label_specs())
    with connect_cvat_client(conn) as client:
        has_anns = upload_annotations and any(f.annotations for f in ordered_frames)
        if has_anns:
            with tempfile.TemporaryDirectory() as tmp_dir:
                xml_path = Path(tmp_dir) / "annotations.xml"
                export_frames_to_cvat_xml(ordered_frames, xml_path)
                _strip_scene_tags_in_xml(xml_path)
                task = client.tasks.create_from_data(
                    spec=spec,
                    resources=resources,
                    annotation_path=str(xml_path),
                    annotation_format="CVAT 1.1",
                )
        else:
            task = client.tasks.create_from_data(spec=spec, resources=resources)

        jobs = task.get_jobs()
        job_id = int(jobs[0].id) if jobs else 0
        task_id = int(task.id)

    return {
        "task_id": task_id,
        "job_id": job_id,
        "n_frames": len(resources),
        "has_annotations": has_anns,
        "cvat_url": f"{conn.clean_url}/tasks/{task_id}/jobs/{job_id}" if job_id else f"{conn.clean_url}/tasks/{task_id}",
    }


def build_cvat_import_zip(
    frames_with_images: list[FrameRecord],
    output_zip_path: Path | str,
) -> Path:
    """Create a zip bundle (images/ + annotations.xml) ready for manual CVAT upload."""
    out_zip = Path(output_zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    valid = [f for f in frames_with_images if f.image_path and Path(f.image_path).exists()]
    if not valid:
        raise ValueError("Không có ảnh thật để đóng gói CVAT zip.")

    ordered: list[FrameRecord] = []
    for idx, f in enumerate(valid):
        p = Path(str(f.image_path))
        ordered.append(
            FrameRecord(
                image_id=p.name,
                cvat_frame=idx,
                width=f.width,
                height=f.height,
                image_path=str(p),
                scene_attrs=f.scene_attrs,
                annotations=list(f.annotations),
            )
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        xml_path = Path(tmp_dir) / "annotations.xml"
        export_frames_to_cvat_xml(ordered, xml_path)
        _strip_scene_tags_in_xml(xml_path)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(xml_path, arcname="annotations.xml")
            for f in ordered:
                src = Path(str(f.image_path))
                zf.write(src, arcname=f"images/{src.name}")
    return out_zip


def _extract_bool_attr(shape: Any, attr_name_by_id: dict[int, str], key: str, default: bool) -> bool:
    for av in getattr(shape, "attributes", []) or []:
        spec_id = int(getattr(av, "spec_id", -1))
        name = attr_name_by_id.get(spec_id, "").lower()
        if name == key:
            val = str(getattr(av, "value", "")).strip().lower()
            return val in {"true", "1", "yes"}
    return default


def pull_cvat_job_as_frames(
    conn: CVATConnectionConfig,
    task_id: int,
    job_id: int,
    cache_dir: Path | str | None = None,
    local_images_dir: Path | str | None = None,
    download_missing_images: bool = True,
) -> tuple[list[FrameRecord], list[dict[str, Any]]]:
    """Pull real frames, human bounding boxes, and existing CVAT issues from a live CVAT Job."""
    c_dir = Path(cache_dir) if cache_dir else (PROJECT_ROOT / "data" / "cvat_cache" / f"job_{job_id}")
    c_dir.mkdir(parents=True, exist_ok=True)
    local_dir = Path(local_images_dir) if local_images_dir else (PROJECT_ROOT / "data" / "images_subset_2k")

    with connect_cvat_client(conn) as client:
        task = client.tasks.retrieve(int(task_id))
        job = client.jobs.retrieve(int(job_id))

        label_name_by_id: dict[int, str] = {}
        attr_name_by_id: dict[int, str] = {}
        for lbl in task.get_labels():
            raw_name = str(lbl.name)
            norm = CATEGORY_ALIASES.get(raw_name, raw_name)
            label_name_by_id[int(lbl.id)] = norm
            for attr in getattr(lbl, "attributes", []) or []:
                attr_name_by_id[int(attr.id)] = str(attr.name)

        frames_meta = job.get_frames_info()
        ann_data = job.get_annotations()
        raw_issues = job.get_issues()

        # Index shapes by exact CVAT frame index
        shapes_by_frame: dict[int, list[BBoxAnnotation]] = {}
        for sh in getattr(ann_data, "shapes", []) or []:
            sh_type = str(getattr(sh, "type", "rectangle")).lower()
            if "rectangle" not in sh_type:
                continue
            pts = [float(v) for v in (getattr(sh, "points", []) or [])]
            if len(pts) < 4:
                continue
            lbl_id = int(getattr(sh, "label_id", -1))
            cat = label_name_by_id.get(lbl_id, "")
            if cat not in set(BDD100K_CLASSES):
                continue
            f_idx = int(getattr(sh, "frame", 0))
            sh_id = int(getattr(sh, "id", 0) or (len(shapes_by_frame.get(f_idx, [])) + 1))
            occ = bool(getattr(sh, "occluded", False)) or _extract_bool_attr(
                sh, attr_name_by_id, "occluded", False
            )
            trunc = _extract_bool_attr(sh, attr_name_by_id, "truncated", False)
            shapes_by_frame.setdefault(f_idx, []).append(
                BBoxAnnotation(
                    ann_id=sh_id,
                    category=cat,
                    bbox=pts[:4],
                    occluded=occ,
                    truncated=trunc,
                )
            )

        existing_issues: list[dict[str, Any]] = []
        for iss in raw_issues or []:
            existing_issues.append(
                {
                    "id": int(getattr(iss, "id", 0)),
                    "frame": int(getattr(iss, "frame", 0)),
                    "position": [float(v) for v in (getattr(iss, "position", []) or [])],
                    "resolved": bool(getattr(iss, "resolved", False)),
                    "message": str(getattr(iss, "message", "")),
                }
            )

        start_frame = int(getattr(job, "start_frame", 0) or 0)
        records: list[FrameRecord] = []
        for idx, meta in enumerate(frames_meta):
            f_idx = int(getattr(meta, "frame", start_frame + idx) if hasattr(meta, "frame") else (start_frame + idx))
            fname = Path(str(getattr(meta, "name", f"frame_{f_idx:04d}.jpg"))).name
            fw = int(getattr(meta, "width", 1280) or 1280)
            fh = int(getattr(meta, "height", 720) or 720)

            cand_local = local_dir / fname
            cand_cache = c_dir / fname
            img_path: Path | None = None
            if cand_local.exists():
                img_path = cand_local
            elif cand_cache.exists():
                img_path = cand_cache
            elif download_missing_images:
                raw_stream = job.get_frame(f_idx, quality="original")
                raw_bytes = raw_stream.read()
                cand_cache.write_bytes(raw_bytes)
                img_path = cand_cache

            brightness, glare, blur = 128.0, 0.01, 180.0
            if img_path and img_path.exists():
                brightness, glare, blur = compute_image_optical_stats(img_path)

            records.append(
                FrameRecord(
                    image_id=fname,
                    cvat_frame=f_idx,
                    width=fw,
                    height=fh,
                    image_path=str(img_path) if img_path else None,
                    scene_attrs=SceneAttributes(
                        weather="clear",
                        scene="city street",
                        timeofday="night" if brightness < 75.0 else "daytime",
                        brightness=brightness,
                        glare_ratio=glare,
                        blur_score=blur,
                        annotator_id="cvat_live",
                        annotation_time_sec=25.0,
                    ),
                    annotations=shapes_by_frame.get(f_idx, []),
                    predictions=[],
                )
            )

    return records, existing_issues


def audit_cvat_frames_and_build_queue(
    frames: list[FrameRecord],
    config: dict[str, Any],
    task_id: int,
    job_id: int,
    base_url: str,
    model_path: Path | str | None = None,
    predictions_parquet: Path | str | None = None,
    conf_thresh: float = 0.28,
    use_tta: bool = True,
    use_sahi: bool = False,
) -> tuple[list[FrameRecord], list[RankedFrameResult], Any, dict[str, list[SuspectRegion]]]:
    """Run live model (.pt/.onnx) or pre-exported parquet + CCCL on real CVAT frames."""
    from src.inference.local_detector import predict_image_to_predictions

    # 1) Populate ModelPredictions on every real CVAT frame
    parquet_map: dict[str, list[ModelPrediction]] = {}
    if predictions_parquet and Path(predictions_parquet).exists():
        import pandas as pd

        df_pq = pd.read_parquet(predictions_parquet)
        for image_id, grp in df_pq.groupby("image_id", sort=False):
            plist: list[ModelPrediction] = []
            for r in grp.itertuples(index=False):
                probs = json.loads(r.class_probs_json) if isinstance(r.class_probs_json, str) else {}
                plist.append(
                    ModelPrediction(
                        pred_id=int(r.pred_id),
                        category=str(r.category),
                        bbox=[float(r.x1), float(r.y1), float(r.x2), float(r.y2)],
                        confidence=float(r.confidence),
                        class_probs=probs,
                        source=str(r.source),
                    )
                )
            parquet_map[str(image_id)] = plist

    for f in frames:
        if f.image_id in parquet_map and model_path is None:
            f.predictions = parquet_map[f.image_id]
        elif model_path is not None and f.image_path and Path(f.image_path).exists():
            with Image.open(f.image_path) as im:
                f.predictions = predict_image_to_predictions(
                    im,
                    model_path,
                    conf_thresh=conf_thresh,
                    use_sahi=use_sahi,
                    use_tta=use_tta,
                )
        elif f.image_id in parquet_map:
            f.predictions = parquet_map[f.image_id]

    # 2) Extract 4-signal + CCCL features (auto-detects no stopwatch telemetry!)
    f_df, reasons_map = extract_batch_signals(frames, config)
    ranker_path = PROJECT_ROOT / "outputs" / "ranker_model.joblib"
    ranker = (
        SpotlightQCMetaRanker.load(ranker_path)
        if ranker_path.exists()
        else SpotlightQCMetaRanker()
    )
    probs = ranker.predict_scores(f_df)

    # Override CVAT config with the exact live Task/Job/URL so deep links point 1:1 to CVAT
    cfg_live = json.loads(json.dumps(config))
    cfg_live["cvat"]["base_url"] = base_url.strip().rstrip("/")
    cfg_live["cvat"]["default_task_id"] = int(task_id)
    cfg_live["cvat"]["default_job_id"] = int(job_id)

    queue = build_ranked_review_queue(frames, f_df, reasons_map, probs, cfg_live)
    for q in queue:
        q.cvat_url = build_cvat_deep_link(base_url, int(task_id), int(job_id), q.cvat_frame)
    return frames, queue, f_df, reasons_map


def push_suspect_issues_to_cvat(
    conn: CVATConnectionConfig,
    job_id: int,
    queue_items: list[RankedFrameResult],
    min_risk_score: float = 20.0,
    include_severities: set[str] | None = None,
    max_issues_per_frame: int = 4,
) -> dict[str, Any]:
    """Push SpotlightQC + CCCL suspect regions directly into CVAT as anchored Issues."""
    from cvat_sdk.api_client import models

    sev_filter = include_severities or {"CRITICAL", "HIGH", "MEDIUM"}
    created_ids: list[int] = []
    skipped_dup = 0
    errors: list[str] = []

    with connect_cvat_client(conn) as client:
        job = client.jobs.retrieve(int(job_id))
        existing = job.get_issues() or []
        seen_sigs = {
            (int(getattr(iss, "frame", -1)), str(getattr(iss, "message", "")).strip())
            for iss in existing
        }

        for item in queue_items:
            if item.risk_score < min_risk_score:
                continue
            pushed_here = 0
            for reason in item.reasons:
                if reason.severity not in sev_filter:
                    continue
                if pushed_here >= max_issues_per_frame:
                    break
                msg = f"[SpotlightQC | {reason.issue_type} | {reason.severity}] {reason.message_vi}"
                sig = (int(item.cvat_frame), msg.strip())
                if sig in seen_sigs:
                    skipped_dup += 1
                    continue

                if reason.bbox_hint and len(reason.bbox_hint) >= 4:
                    pos = [round(float(v), 2) for v in reason.bbox_hint[:4]]
                else:
                    pos = [20.0, 20.0, 150.0, 70.0]

                try:
                    req = models.IssueWriteRequest(
                        frame=int(item.cvat_frame),
                        job=int(job_id),
                        position=pos,
                        message=msg,
                    )
                    issue_obj, _ = client.api_client.issues_api.create(req)
                    iss_id = int(getattr(issue_obj, "id", 0)) if issue_obj is not None else 0
                    created_ids.append(iss_id)
                    seen_sigs.add(sig)
                    pushed_here += 1
                except Exception as exc:
                    errors.append(f"frame={item.cvat_frame}: {exc}")

    return {
        "created_count": len(created_ids),
        "created_issue_ids": created_ids,
        "skipped_duplicate": skipped_dup,
        "errors": errors,
    }
