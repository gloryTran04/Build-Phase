"""Uploaded batches: parse CVAT XML / BDD100K JSON / zip archives and run the live detector."""

from __future__ import annotations

import io
import logging
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import BDD100K_CLASSES, PROJECT_ROOT, team_predictions_parquet
from src.cvat_bridge.client import parse_cvat_xml
from src.data.bdd100k_parser import compute_image_optical_stats, parse_bdd100k_json
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction
from src.workspace.detectors import TEAM_6CLASS_NAMES
from src.workspace.loaders import predictions_from_parquet_group

logger = logging.getLogger(__name__)


def parse_upload_frames(
    filename: str, raw_bytes: bytes, known_frames: Iterable[FrameRecord]
) -> tuple[str, list[FrameRecord]]:
    """Turn an uploaded CVAT XML, BDD100K JSON or zip into frames, reusing images and predictions already known."""
    safe_stem = Path(filename).stem.replace(" ", "_")[:32]
    did = f"upload_{safe_stem}_{int(time.time()) % 10000}"
    up_dir = PROJECT_ROOT / "data" / "uploaded_batches" / did
    up_dir.mkdir(parents=True, exist_ok=True)

    # Reuse predictions & local HD images from existing datasets whenever image_ids match
    known_img_paths: dict[str, str] = {}
    known_preds: dict[str, list[ModelPrediction]] = {}
    for f in known_frames:
        if f.image_path and Path(f.image_path).exists():
            known_img_paths.setdefault(f.image_id, f.image_path)
        if f.predictions:
            known_preds.setdefault(f.image_id, f.predictions)

    # Also scan local image folders if needed
    for folder in [
        PROJECT_ROOT / "data" / "images_subset_2k",
        PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "train",
        PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "val",
        PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "test",
    ]:
        if folder.exists():
            for p in folder.glob("*.jpg"):
                known_img_paths.setdefault(p.name, str(p))

    lower = filename.lower()
    frames: list[FrameRecord] = []

    if lower.endswith(".xml"):
        xml_file = up_dir / Path(filename).name
        xml_file.write_bytes(raw_bytes)
        frames = parse_cvat_xml(xml_file)
    elif lower.endswith(".json"):
        json_file = up_dir / Path(filename).name
        json_file.write_bytes(raw_bytes)
        frames = parse_bdd100k_json(json_file)
    elif lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            root = up_dir.resolve()
            for member in zf.infolist():
                target = (up_dir / member.filename).resolve()
                if root not in target.parents and target != root:
                    raise ValueError(f"Unsafe path inside ZIP: {member.filename}")
            zf.extractall(up_dir)
        upload_imgs: dict[str, str] = {}
        for img_p in up_dir.rglob("*"):
            if img_p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not img_p.name.startswith("._"):
                known_img_paths[img_p.name] = str(img_p)
                upload_imgs[img_p.name] = str(img_p)
        xmls = [x for x in up_dir.rglob("*.xml") if not x.name.startswith("._")]
        jsons = [j for j in up_dir.rglob("*.json") if "manifest" not in j.name and not j.name.startswith("._")]
        if xmls:
            frames = parse_cvat_xml(xmls[0])
        elif jsons:
            frames = parse_bdd100k_json(jsons[0])
        else:
            # Parse YOLO .txt + images inside zip
            txts = sorted(t for t in up_dir.rglob("*.txt") if not t.name.startswith("._"))
            stem_to_img = {Path(k).stem: Path(v) for k, v in upload_imgs.items()}
            for k, v in known_img_paths.items():
                stem_to_img.setdefault(Path(k).stem, Path(v))
            idx = 0
            for txt_p in txts:
                if txt_p.name in {"classes.txt", "train.txt", "val.txt", "test.txt"}:
                    continue
                stem = txt_p.stem
                img_match = stem_to_img.get(stem)
                img_name = img_match.name if img_match else f"{stem}.jpg"
                w, h = 1280, 720
                if img_match is not None:
                    try:
                        from PIL import Image as _PILImage

                        with _PILImage.open(img_match) as _im:
                            w, h = _im.size
                    except OSError as exc:
                        logger.warning("Could not read size of %s, assuming 1280x720: %s", img_match, exc)
                anns: list[BBoxAnnotation] = []
                for l_i, line in enumerate(txt_p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                    cat = (
                        TEAM_6CLASS_NAMES[cid]
                        if 0 <= cid < len(TEAM_6CLASS_NAMES)
                        else (BDD100K_CLASSES[cid] if 0 <= cid < len(BDD100K_CLASSES) else "car")
                    )
                    x1 = max(0.0, (cx - bw / 2.0) * w)
                    y1 = max(0.0, (cy - bh / 2.0) * h)
                    x2 = min(float(w), (cx + bw / 2.0) * w)
                    y2 = min(float(h), (cy + bh / 2.0) * h)
                    anns.append(BBoxAnnotation(ann_id=l_i, category=cat, bbox=[x1, y1, x2, y2]))
                frames.append(
                    FrameRecord(
                        image_id=img_name,
                        cvat_frame=idx,
                        width=w,
                        height=h,
                        image_path=str(img_match) if img_match else None,
                        annotations=anns,
                    )
                )
                idx += 1
    else:
        raise ValueError("Unsupported file format. Upload .xml (CVAT 1.1), .json (BDD100K), or .zip.")

    if not frames:
        raise ValueError("No valid annotated frames found in uploaded file.")

    # Attach cached ensemble predictions for images we already scored offline
    for pq_path in [
        team_predictions_parquet(),
        PROJECT_ROOT / "data" / "bang_single_yolo26m_predictions.parquet",
    ]:
        if pq_path.exists():
            needed = {f.image_id for f in frames if f.image_id not in known_preds}
            if needed:
                df_pq = pd.read_parquet(pq_path)
                sub_pq = df_pq[df_pq["image_id"].isin(needed)]
                for iid, grp in sub_pq.groupby("image_id", sort=False):
                    known_preds[str(iid)] = predictions_from_parquet_group(grp)

    for f in frames:
        if not f.image_path and f.image_id in known_img_paths:
            f.image_path = known_img_paths[f.image_id]
        if f.image_path and Path(f.image_path).exists():
            brightness, glare, blur = compute_image_optical_stats(f.image_path)
            f.scene_attrs.brightness = brightness
            f.scene_attrs.glare_ratio = glare
            f.scene_attrs.blur_score = blur
            if brightness < 68.0:
                f.scene_attrs.timeofday = "night"
        if not f.predictions and f.image_id in known_preds:
            f.predictions = known_preds[f.image_id]
    return did, frames


def live_detect_frames(frames: list[FrameRecord], config: dict[str, Any], progress_cb: Any = None) -> dict[str, Any]:
    """Run the CPU ONNX detector on uploaded frames that have an image but no predictions."""
    inf_cfg = config.get("inference") or {}
    need = [f for f in frames if not f.predictions and f.image_path and Path(f.image_path).exists()]
    no_image = sum(1 for f in frames if not f.predictions and not (f.image_path and Path(f.image_path).exists()))
    stats: dict[str, Any] = {
        "needed": len(need),
        "detected": 0,
        "no_image": no_image,
        "cached": sum(1 for f in frames if f.predictions),
        "model": None,
        "sec_per_image": None,
    }
    if not need or inf_cfg.get("enabled", True) is False:
        return stats
    max_imgs = int(inf_cfg.get("max_images_per_upload", 500))
    if len(need) > max_imgs:
        raise ValueError(f"Upload has {len(need)} new images; live detection is limited to {max_imgs} per batch.")

    from PIL import Image as _PILImage

    from src.inference.onnx_detector import get_live_detector

    det = get_live_detector(config)
    if det is None:
        stats["model"] = "unavailable"
        return stats
    stats["model"] = det.model_path.name
    conf = float(inf_cfg.get("conf_thresh", 0.25))
    tta = bool(inf_cfg.get("hflip_tta", True))
    t0 = time.time()
    if progress_cb:
        progress_cb("detecting", 0, len(need))
    for i, f in enumerate(need, start=1):
        if not f.image_path:
            continue
        with _PILImage.open(f.image_path) as im:
            f.predictions = det.predict(im, conf_thresh=conf, hflip_tta=tta)
        stats["detected"] = i
        if progress_cb:
            progress_cb("detecting", i, len(need))
    stats["sec_per_image"] = round((time.time() - t0) / max(1, len(need)), 2)
    return stats
