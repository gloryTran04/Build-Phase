"""Live local detector inference (.pt GPU/CPU and .onnx CPU fallback) + CCCL Audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from src.config import BDD100K_CLASSES, PROJECT_ROOT, load_config
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import build_ranked_review_queue
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction, RankedFrameResult, SceneAttributes
from src.signals.extractor import extract_batch_signals
from src.signals.geometry_rules import compute_iou, evaluate_geometry_and_attribute_rules

CAT_SET = set(BDD100K_CLASSES)


def discover_local_models(models_dir: Path | None = None) -> list[Path]:
    """Return available fine-tuned .pt and .onnx model files under models/."""
    m_dir = models_dir or (PROJECT_ROOT / "models")
    if not m_dir.exists():
        return []
    files = list(m_dir.glob("*.pt")) + list(m_dir.glob("*.onnx"))
    return sorted(files, key=lambda p: (0 if p.suffix == ".pt" else 1, p.name))


def predict_image_to_predictions(
    image: Image.Image,
    model_path: Path | str,
    conf_thresh: float = 0.28,
    use_sahi: bool = True,
    imgsz: int = 768,
    use_tta: bool = False,
) -> list[ModelPrediction]:
    """Run Ultralytics YOLO (.pt or .onnx) with optional SAHI & Flip-TTA consensus + cross-source NMS."""
    from ultralytics import YOLO

    m_path = Path(model_path)
    is_onnx = m_path.suffix.lower() == ".onnx"
    model = YOLO(str(m_path), task="detect")
    im_rgb = image.convert("RGB")
    w, h = im_rgb.size

    raw_cands: list[dict[str, Any]] = []

    def _run_crop(
        crop_im: Image.Image,
        crop_imgsz: int,
        c_thr: float,
        x_off: float,
        y_off: float,
        src: str,
        view_id: int,
        flipped: bool = False,
    ) -> None:
        predict_kwargs: dict[str, Any] = {
            "imgsz": crop_imgsz,
            "conf": c_thr,
            "iou": 0.55,
            "verbose": False,
        }
        if is_onnx:
            predict_kwargs["device"] = "cpu"
        res = model.predict(crop_im, **predict_kwargs)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return
        for xyxy, conf, cid in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        ):
            name = str(model.names.get(int(cid), ""))
            if name not in CAT_SET:
                continue
            bx1 = float(xyxy[0]) + x_off
            by1 = float(xyxy[1]) + y_off
            bx2 = float(xyxy[2]) + x_off
            by2 = float(xyxy[3]) + y_off
            if flipped:
                bx1, bx2 = float(w) - bx2, float(w) - bx1
            raw_cands.append(
                {
                    "category": name,
                    "bbox": [max(0.0, bx1), max(0.0, by1), min(float(w), bx2), min(float(h), by2)],
                    "confidence": float(conf),
                    "source": src,
                    "view_id": view_id,
                }
            )

    raw_conf = max(0.18, conf_thresh * 0.80) if use_tta else conf_thresh
    _run_crop(im_rgb, imgsz, raw_conf, 0.0, 0.0, "full", view_id=0, flipped=False)

    if use_tta:
        im_flip = im_rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        _run_crop(im_flip, imgsz, raw_conf, 0.0, 0.0, "full", view_id=1, flipped=True)

    if use_sahi:
        tw, th = max(64, int(w * 0.60)), max(64, int(h * 0.60))
        sahi_imgsz = imgsz if is_onnx else 640
        for ox, oy in [(0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)]:
            _run_crop(
                im_rgb.crop((ox, oy, ox + tw, oy + th)),
                sahi_imgsz,
                max(raw_conf, 0.25),
                float(ox),
                float(oy),
                "sahi",
                view_id=0,
                flipped=False,
            )

    # Same-class cross-source & cross-view fusion (merges full + SAHI + Flip-TTA cleanly)
    clusters: list[dict[str, Any]] = []
    for cand in sorted(raw_cands, key=lambda c: c["confidence"], reverse=True):
        matched = None
        for cl in clusters:
            if cl["category"] == cand["category"] and compute_iou(cl["bbox"], cand["bbox"]) >= 0.50:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "category": cand["category"],
                    "bbox": list(cand["bbox"]),
                    "members": [cand],
                    "views": {cand["view_id"]},
                    "sources": {cand["source"]},
                }
            )
        else:
            matched["members"].append(cand)
            matched["views"].add(cand["view_id"])
            matched["sources"].add(cand["source"])
            w_sum = sum(m["confidence"] for m in matched["members"])
            matched["bbox"] = [
                sum(m["bbox"][k] * m["confidence"] for m in matched["members"]) / max(1e-9, w_sum) for k in range(4)
            ]

    n_views_total = 2 if use_tta else 1
    consolidated: list[dict[str, Any]] = []
    for cl in clusters:
        n_votes = len(cl["views"])
        vote_ratio = n_votes / n_views_total
        # Average top confidence across distinct views when TTA is active
        view_best: dict[int, float] = {}
        for m in cl["members"]:
            vid = m["view_id"]
            view_best[vid] = max(view_best.get(vid, 0.0), m["confidence"])
        base_conf = sum(view_best.values()) / max(1, len(view_best))

        if use_tta:
            cal_conf = min(0.995, base_conf * (1.04 if n_votes >= 2 else 0.90))
            min_keep = conf_thresh * 0.85 if n_votes >= 2 else conf_thresh
        else:
            cal_conf = max(view_best.values())
            min_keep = conf_thresh

        if cal_conf < min_keep:
            continue

        dual_scale = ("full" in cl["sources"]) and ("sahi" in cl["sources"])
        src = "full" if "full" in cl["sources"] else "sahi"
        cf = round(float(cal_conf), 4)
        probs = {
            cl["category"]: cf,
            "__votes__": float(n_votes),
            "__vote_ratio__": round(float(vote_ratio), 4),
            "__has_yolo__": 1.0,
            "__dual_scale__": 1.0 if dual_scale else 0.0,
        }
        consolidated.append(
            {
                "category": cl["category"],
                "bbox": [round(float(v), 2) for v in cl["bbox"]],
                "confidence": cf,
                "class_probs": probs,
                "source": src,
            }
        )

    # Cross-class suppression (IoU >= 0.75) so conflicting labels don't stack on one object
    consolidated.sort(key=lambda p: p["confidence"], reverse=True)
    final_preds: list[ModelPrediction] = []
    for item in consolidated:
        if any(k.category != item["category"] and compute_iou(k.bbox, item["bbox"]) >= 0.75 for k in final_preds):
            continue
        final_preds.append(
            ModelPrediction(
                pred_id=len(final_preds) + 1,
                category=item["category"],
                bbox=item["bbox"],
                confidence=item["confidence"],
                class_probs=item["class_probs"],
                source=item["source"],
            )
        )

    return final_preds


def build_frame_from_uploaded_image(
    image_id: str,
    image: Image.Image,
    predictions: list[ModelPrediction],
    annotations: list[BBoxAnnotation] | None = None,
) -> tuple[FrameRecord, dict[str, Any]]:
    """Package a single uploaded photo into a FrameRecord ready for SpotlightQC rules."""
    import numpy as np

    im_rgb = image.convert("RGB")
    w, h = im_rgb.size
    gray = np.asarray(im_rgb.convert("L"), dtype=np.float32)
    brightness = float(np.mean(gray))
    glare_ratio = float(np.mean(gray > 245.0))
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    blur_score = float(np.var(lap))

    anns = (
        list(annotations)
        if annotations is not None
        else [
            BBoxAnnotation(
                ann_id=i + 1,
                category=p.category,
                bbox=list(p.bbox),
                occluded=False,
                truncated=False,
            )
            for i, p in enumerate(predictions)
        ]
    )

    frame = FrameRecord(
        image_id=image_id,
        cvat_frame=0,
        width=w,
        height=h,
        image_path=None,
        scene_attrs=SceneAttributes(
            weather="clear",
            scene="city street",
            timeofday="night" if brightness < 75.0 else "daytime",
            brightness=brightness,
            glare_ratio=glare_ratio,
            blur_score=blur_score,
        ),
        annotations=anns,
        predictions=predictions,
    )
    return frame, {"brightness": brightness, "glare_ratio": glare_ratio, "blur_score": blur_score}


def audit_single_image_with_cccl(
    image_id: str,
    image: Image.Image,
    model_path: Path | str,
    annotations: list[BBoxAnnotation] | None = None,
    conf_thresh: float = 0.30,
    use_sahi: bool = False,
    use_tta: bool = True,
    config: dict[str, Any] | None = None,
) -> tuple[FrameRecord, RankedFrameResult, dict[str, Any]]:
    """Run live .pt/.onnx detection (with Flip-TTA) + CCCL error discovery on one image."""
    cfg = config or load_config()
    preds = predict_image_to_predictions(
        image,
        model_path,
        conf_thresh=conf_thresh,
        use_sahi=use_sahi,
        use_tta=use_tta,
    )
    frame, metrics = build_frame_from_uploaded_image(image_id, image, preds, annotations=annotations)

    if annotations is None:
        _, geom_reasons = evaluate_geometry_and_attribute_rules(frame, cfg)
        raw_prob = min(0.95, 0.08 * len(geom_reasons))
        result = RankedFrameResult(
            rank=1,
            image_id=image_id,
            cvat_frame=0,
            risk_score=round(raw_prob * 100.0, 2),
            raw_prob=round(raw_prob, 4),
            priority_tier="HIGH" if len(geom_reasons) >= 2 else "LOW",
            estimated_manual_sec=round(14.0 + 1.35 * len(frame.annotations), 1),
            estimated_spotlight_sec=round(max(4.5, 6.0 + 0.65 * len(geom_reasons)), 1),
            cvat_url="",
            reasons=geom_reasons,
        )
        return frame, result, metrics

    f_df, r_map = extract_batch_signals([frame], cfg)
    ranker_path = PROJECT_ROOT / "outputs" / "ranker_model.joblib"
    ranker = SpotlightQCMetaRanker.load(ranker_path) if ranker_path.exists() else SpotlightQCMetaRanker()
    probs = ranker.predict_scores(f_df)
    queue = build_ranked_review_queue([frame], f_df, r_map, probs, cfg)
    return frame, queue[0], metrics
