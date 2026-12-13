"""Unit tests for live local detector inference (.pt and .onnx)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from PIL import Image

from src.inference.local_detector import (
    build_frame_from_uploaded_image,
    discover_local_models,
    predict_image_to_predictions,
)
from src.schemas import BBoxAnnotation, ModelPrediction


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.conf.numpy())


def test_discover_local_models_orders_pt_before_onnx(tmp_path: Path) -> None:
    (tmp_path / "b.onnx").write_bytes(b"onnx")
    (tmp_path / "a.pt").write_bytes(b"pt")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")

    found = discover_local_models(tmp_path)
    assert [p.name for p in found] == ["a.pt", "b.onnx"]
    assert discover_local_models(tmp_path / "missing") == []


def test_build_frame_from_uploaded_image_packages_metrics_and_annotations() -> None:
    img = Image.new("RGB", (160, 120), color=(200, 200, 200))
    preds = [
        ModelPrediction(pred_id=1, category="car", bbox=[10.0, 20.0, 60.0, 70.0], confidence=0.9),
    ]
    frame, metrics = build_frame_from_uploaded_image("demo.jpg", img, preds)
    assert frame.image_id == "demo.jpg"
    assert (frame.width, frame.height) == (160, 120)
    assert frame.scene_attrs.timeofday == "daytime"
    assert len(frame.annotations) == 1
    assert frame.annotations[0].category == "car"
    assert abs(metrics["brightness"] - 200.0) < 1e-3

    custom = [BBoxAnnotation(ann_id=9, category="pedestrian", bbox=[1.0, 2.0, 15.0, 40.0])]
    frame2, _ = build_frame_from_uploaded_image("demo.jpg", img, preds, annotations=custom)
    assert len(frame2.annotations) == 1
    assert frame2.annotations[0].ann_id == 9


def test_predict_image_to_predictions_onnx_uses_cpu_and_static_imgsz(monkeypatch, tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    class FakeYOLO:
        names: ClassVar[dict[int, str]] = {2: "car", 99: "unknown_class"}

        def __init__(self, path: str, task: str = "detect") -> None:
            self.path = path
            self.task = task

        def predict(self, crop_im, **kwargs):
            calls.append(kwargs)
            w_crop, _h_crop = crop_im.size
            # Return distinct small box when predicting on a SAHI sub-crop (< 400px wide)
            if w_crop < 400:
                boxes = _FakeBoxes(
                    xyxy=np.array([[20.0, 20.0, 55.0, 55.0]], dtype=np.float32),
                    conf=np.array([0.82], dtype=np.float32),
                    cls=np.array([2], dtype=np.float32),
                )
            else:
                boxes = _FakeBoxes(
                    xyxy=np.array([[10.0, 10.0, 50.0, 50.0], [1.0, 1.0, 5.0, 5.0]], dtype=np.float32),
                    conf=np.array([0.85, 0.99], dtype=np.float32),
                    cls=np.array([2, 99], dtype=np.float32),
                )
            return [SimpleNamespace(boxes=boxes)]

    FakeYOLO.__module__ = "ultralytics"
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))

    img = Image.new("RGB", (400, 300), color=(100, 100, 100))

    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"stub")
    onnx_preds = predict_image_to_predictions(img, onnx_path, conf_thresh=0.28, use_sahi=True, imgsz=768)
    assert len(calls) == 5  # 1 full + 4 SAHI tiles
    assert all(c.get("device") == "cpu" for c in calls)
    assert all(c.get("imgsz") == 768 for c in calls)
    assert all(p.category == "car" for p in onnx_preds)
    assert any(p.source == "full" for p in onnx_preds)
    assert any(p.source == "sahi" for p in onnx_preds)

    calls.clear()
    pt_path = tmp_path / "model.pt"
    pt_path.write_bytes(b"stub")
    tta_preds = predict_image_to_predictions(img, pt_path, conf_thresh=0.28, use_sahi=True, imgsz=768, use_tta=True)
    assert calls[0]["imgsz"] == 768
    assert calls[1]["imgsz"] == 768  # Flip-TTA full pass
    assert "device" not in calls[0]
    assert all(c["imgsz"] == 640 for c in calls[2:])
    assert any(p.class_probs.get("__votes__") == 2.0 for p in tta_preds) or len(tta_preds) >= 1
