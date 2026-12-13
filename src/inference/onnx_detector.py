"""Lightweight CPU detector for live uploads (onnxruntime + numpy only, no torch).

Runs a YOLO model exported with ``end2end=False`` (raw head: 4 box rows + one
sigmoid score row per class), applies class-aware NMS, optionally fuses an
original + horizontal-flip view, and returns ``ModelPrediction`` objects in the
same ``class_probs`` layout as the offline ensemble parquet so every downstream
signal (MISSING_OBJECT, CLASS_CONFUSION, BOUNDARY_MISMATCH, GHOST_BOX, CCCL)
works unchanged.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import BDD100K_CLASSES, PROJECT_ROOT
from src.schemas import ModelPrediction

_SESSION_CACHE: dict[str, OnnxYoloDetector] = {}
_CACHE_LOCK = threading.Lock()


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a1 = (box[2] - box[0]) * (box[3] - box[1])
    a2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def _nms_class_aware(
    boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, iou_thr: float, max_det: int
) -> np.ndarray:
    keep: list[int] = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-scores[idx])]
        while idx.size:
            i = idx[0]
            keep.append(int(i))
            if idx.size == 1:
                break
            ious = _iou_one_to_many(boxes[i], boxes[idx[1:]])
            idx = idx[1:][ious < iou_thr]
    keep_arr = np.array(keep, dtype=int)
    if keep_arr.size:
        keep_arr = keep_arr[np.argsort(-scores[keep_arr])][:max_det]
    return keep_arr


@dataclass
class _ViewDet:
    box: np.ndarray  # xyxy in original image pixels
    cls: int
    score: float
    score_vec: np.ndarray  # per-class sigmoid scores


class OnnxYoloDetector:
    """Raw-head YOLO ONNX model wrapped for CPU inference."""

    def __init__(self, model_path: Path | str, num_threads: int | None = None) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = int(num_threads)
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.imgsz = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 768
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.names = self._parse_names(meta.get("names", ""))
        self._run_lock = threading.Lock()

    @staticmethod
    def _parse_names(raw: str) -> list[str]:
        import ast

        try:
            parsed = ast.literal_eval(raw) if raw else {}
        except (ValueError, SyntaxError):
            parsed = {}
        if isinstance(parsed, dict) and parsed:
            return [str(parsed[k]) for k in sorted(parsed)]
        return ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]

    def _letterbox(self, im: Image.Image) -> tuple[np.ndarray, float, float, float]:
        w, h = im.size
        s = self.imgsz
        r = min(s / w, s / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (s, s), (114, 114, 114))
        pad_x, pad_y = (s - nw) / 2.0, (s - nh) / 2.0
        canvas.paste(resized, (int(round(pad_x - 0.1)), int(round(pad_y - 0.1))))
        arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return np.ascontiguousarray(arr), r, float(int(round(pad_x - 0.1))), float(int(round(pad_y - 0.1)))

    def _run_view(self, im: Image.Image, pre_conf: float, nms_iou: float, max_det: int) -> list[_ViewDet]:
        w, h = im.size
        x, r, px, py = self._letterbox(im)
        with self._run_lock:
            out = self.session.run(None, {self.input_name: x})[0][0]  # (4+nc, N)
        boxes_cxcywh = out[:4].T
        scores_all = out[4:].T  # (N, nc)
        cls = scores_all.argmax(axis=1)
        best = scores_all[np.arange(scores_all.shape[0]), cls]
        mask = best >= pre_conf
        if not np.any(mask):
            return []
        b = boxes_cxcywh[mask]
        sc = scores_all[mask]
        cls, best = cls[mask], best[mask]
        xyxy = np.stack(
            [b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1
        )
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - px) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - py) / r
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        keep = _nms_class_aware(xyxy, best, cls, nms_iou, max_det)
        return [_ViewDet(xyxy[i].copy(), int(cls[i]), float(best[i]), sc[i].copy()) for i in keep]

    def predict(
        self,
        image: Image.Image,
        conf_thresh: float = 0.25,
        hflip_tta: bool = True,
        nms_iou: float = 0.6,
        fuse_iou: float = 0.55,
        max_det: int = 300,
    ) -> list[ModelPrediction]:
        im = image.convert("RGB")
        w, _ = im.size
        pre_conf = max(0.05, conf_thresh * 0.6)
        views: list[list[_ViewDet]] = [self._run_view(im, pre_conf, nms_iou, max_det)]
        if hflip_tta:
            flipped = self._run_view(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), pre_conf, nms_iou, max_det)
            for d in flipped:
                x1, x2 = float(w) - d.box[2], float(w) - d.box[0]
                d.box[0], d.box[2] = x1, x2
            views.append(flipped)
        n_views = len(views)

        clusters: list[dict[str, Any]] = []
        flat = [(vi, d) for vi, dets in enumerate(views) for d in dets]
        flat.sort(key=lambda t: -t[1].score)
        for vi, d in flat:
            target = None
            for cl in clusters:
                if (
                    cl["cls"] == d.cls
                    and vi not in cl["by_view"]
                    and _iou_one_to_many(cl["box"], d.box[None])[0] >= fuse_iou
                ):
                    target = cl
                    break
            if target is None:
                clusters.append({"cls": d.cls, "box": d.box.copy(), "by_view": {vi: d}})
            else:
                target["by_view"][vi] = d
                members = list(target["by_view"].values())
                wts = np.array([m.score for m in members])
                target["box"] = (np.stack([m.box for m in members]) * wts[:, None]).sum(0) / max(wts.sum(), 1e-9)

        preds: list[ModelPrediction] = []
        for cl in sorted(clusters, key=lambda c: -max(m.score for m in c["by_view"].values())):
            members = list(cl["by_view"].values())
            votes = len(members)
            mean_score = float(np.mean([m.score for m in members]))
            conf = mean_score if (votes == n_views or n_views == 1) else mean_score * 0.90
            if conf < conf_thresh:
                continue
            vec = np.mean([m.score_vec for m in members], axis=0)
            category = self.names[cl["cls"]] if cl["cls"] < len(self.names) else "car"
            probs: dict[str, float] = {c: 0.0001 for c in BDD100K_CLASSES}
            for ci, name in enumerate(self.names):
                if name in probs and ci < vec.size:
                    probs[name] = round(float(vec[ci]), 5)
            probs[category] = round(conf, 5)
            probs.update(
                {
                    "__votes__": float(votes),
                    "__vote_ratio__": round(votes / n_views, 4),
                    "__has_yolo__": 1.0,
                    "__has_rtdetr__": 0.0,
                    "__dual_scale__": 0.0,
                }
            )
            preds.append(
                ModelPrediction(
                    pred_id=len(preds) + 1,
                    category=category,
                    bbox=[round(float(v), 2) for v in cl["box"]],
                    confidence=round(conf, 5),
                    class_probs=probs,
                    source="full",
                )
            )
        return preds


def resolve_live_model_path(config: dict[str, Any] | None = None) -> Path | None:
    """Return the configured ONNX model, else the first *.onnx under models/."""
    cfg_path = ((config or {}).get("inference") or {}).get("model_path")
    if cfg_path:
        p = Path(cfg_path)
        p = p if p.is_absolute() else PROJECT_ROOT / p
        if p.exists():
            return p
    models_dir = PROJECT_ROOT / "models"
    found = sorted(models_dir.glob("*.onnx")) if models_dir.exists() else []
    return found[0] if found else None


def get_live_detector(config: dict[str, Any] | None = None) -> OnnxYoloDetector | None:
    """Cached detector instance, or None when no ONNX model / onnxruntime is available."""
    path = resolve_live_model_path(config)
    if path is None:
        return None
    key = str(path.resolve())
    with _CACHE_LOCK:
        if key not in _SESSION_CACHE:
            try:
                threads = ((config or {}).get("inference") or {}).get("num_threads")
                _SESSION_CACHE[key] = OnnxYoloDetector(path, num_threads=threads)
            except ImportError:
                return None
        return _SESSION_CACHE[key]
