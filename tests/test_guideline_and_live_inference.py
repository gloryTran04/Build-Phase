"""Guideline profiles (ported from Bang's branch) and the live ONNX detector for uploads."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, load_config
from src.guideline import (
    GuidelineProfile,
    apply_guideline_to_config,
    builtin_guideline_presets,
    guideline_from_config,
    parse_guideline_docx,
    unmapped_fields,
)
from src.schemas import SuspectRegion
from src.signals.extractor import _apply_guideline_scope


def _minimal_docx(text: str, classes: str) -> bytes:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        "<w:tbl><w:tr>"
        "<w:tc><w:p><w:r><w:t>Object instance</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Rectangle / Bounding Box</w:t></w:r></w:p></w:tc>"
        f"<w:tc><w:p><w:r><w:t>{classes}</w:t></w:r></w:p></w:tc>"
        "</w:tr></w:tbl></w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def _region(issue: str, cls: str, bbox: list[float], pattern: str = "") -> SuspectRegion:
    return SuspectRegion(
        issue_type=issue,
        severity="HIGH",
        risk_contribution=1.0,
        bbox_hint=bbox,
        annotation_id=None,
        target_class=cls,
        pattern_key=pattern or f"{issue}:{cls}",
        message_vi="",
    )


def test_default_profile_keeps_config_signals_unchanged() -> None:
    base = load_config()
    applied = apply_guideline_to_config(base, GuidelineProfile())
    base_sig = dict(base["signals"])
    new_sig = dict(applied["signals"])
    assert new_sig.pop("allowed_classes") == []
    assert new_sig == base_sig
    assert unmapped_fields(GuidelineProfile()) == []


def test_presets_change_thresholds_and_round_trip() -> None:
    base = load_config()
    preset = builtin_guideline_presets()["v1_balanced"]
    cfg = apply_guideline_to_config(base, preset)
    assert cfg["signals"]["guideline_min_box_area_px"] == pytest.approx(24.0**2)
    assert cfg["signals"]["min_missing_area_vehicle_px"] >= 576.0
    assert guideline_from_config(cfg).to_dict() == preset.to_dict()
    # Applying twice from the pristine config never compounds
    again = apply_guideline_to_config(base, preset)
    assert again["signals"]["base_class_thresholds"] == cfg["signals"]["base_class_thresholds"]


def test_disabling_occlusion_switches_off_geometry_check() -> None:
    profile = GuidelineProfile(check_occluded=False)
    cfg = apply_guideline_to_config(load_config(), profile)
    assert cfg["signals"]["geometry_guideline"]["check_occluded"] is False
    assert cfg["signals"]["enabled_checks"]["OCCLUSION_CONFLICT"] is False


def test_parse_docx_extracts_bbox_classes_and_attributes() -> None:
    raw = _minimal_docx("Doi tuong bi che khuat danh dau occluded", "car, pedestrian, traffic sign")
    profile, report = parse_guideline_docx(raw)
    assert profile.allowed_classes == ["car", "pedestrian", "traffic sign"]
    assert report["check_occluded"] is True
    assert report["check_truncated"] is False


def test_guideline_scope_filters_suspects() -> None:
    regions = [
        _region("MISSING_OBJECT", "car", [0, 0, 100, 100]),
        _region("MISSING_OBJECT", "car", [0, 0, 10, 10]),  # below 24x24
        _region("MISSING_OBJECT", "bus", [0, 0, 100, 100]),  # out of scope
        _region("CLASS_CONFUSION", "car", [0, 0, 50, 50], "CLASS_CONFUSION:car->truck"),
        _region("GHOST_BOX", "car", [0, 0, 80, 80]),
        _region("BOUNDARY_MISMATCH", "bus", [0, 0, 80, 80]),
    ]
    sig = {
        "allowed_classes": ["car", "pedestrian"],
        "guideline_min_box_area_px": 576.0,
        "enabled_checks": {"GHOST_BOX": False},
    }
    kept = _apply_guideline_scope(regions, sig)
    assert [(r.issue_type, r.target_class) for r in kept] == [
        ("MISSING_OBJECT", "car"),
        ("BOUNDARY_MISMATCH", "bus"),
    ]
    # No guideline -> untouched
    assert _apply_guideline_scope(regions, {"enabled_checks": {"GHOST_BOX": True}}) == regions


_ONNX = PROJECT_ROOT / "models" / "yolo26m_6cls_bang_1024.onnx"
_IMG_DIR = PROJECT_ROOT / "data" / "images_subset_2k"


@pytest.mark.skipif(not _ONNX.exists() or not _IMG_DIR.exists(), reason="live ONNX model or images not available")
def test_onnx_detector_outputs_ensemble_compatible_predictions() -> None:
    pytest.importorskip("onnxruntime")
    from PIL import Image

    from src.inference.onnx_detector import OnnxYoloDetector

    img_path = sorted(_IMG_DIR.glob("*.jpg"))[0]
    det = OnnxYoloDetector(_ONNX)
    with Image.open(img_path) as im:
        w, h = im.size
        preds = det.predict(im, conf_thresh=0.25, hflip_tta=True)
    assert preds, "expected at least one detection on a BDD100K street image"
    for p in preds:
        assert p.confidence >= 0.25
        assert 0.0 <= p.bbox[0] < p.bbox[2] <= w and 0.0 <= p.bbox[1] < p.bbox[3] <= h
        assert p.class_probs[p.category] == pytest.approx(p.confidence)
        assert {"__votes__", "__vote_ratio__", "__has_yolo__"} <= set(p.class_probs)
        assert p.class_probs["__vote_ratio__"] in (0.5, 1.0)


def _team_val_pair() -> tuple[Path, Path] | None:
    labels = PROJECT_ROOT / "data" / "team_6class_2k" / "labels" / "val"
    images = PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "val"
    if not labels.exists():
        return None
    for txt in sorted(labels.glob("*.txt")):
        img = images / f"{txt.stem}.jpg"
        if img.exists():
            return img, txt
    return None


@pytest.mark.skipif(not _ONNX.exists() or _team_val_pair() is None, reason="live ONNX model or team data missing")
def test_upload_job_runs_live_detector_on_new_images() -> None:
    pytest.importorskip("onnxruntime")
    import time

    from fastapi.testclient import TestClient

    from src.api.server import app

    img, txt = _team_val_pair()  # type: ignore[misc]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(img, f"images/pytest_new_{img.name}")
        zf.write(txt, f"labels/pytest_new_{txt.stem}.txt")

    client = TestClient(app)
    job = client.post(
        "/api/batch/upload-job", files={"file": ("pytest_live.zip", buf.getvalue(), "application/zip")}
    ).json()
    deadline = time.time() + 120
    while job["status"] not in ("done", "error") and time.time() < deadline:
        time.sleep(0.5)
        job = client.get(f"/api/batch/jobs/{job['job_id']}").json()
    try:
        assert job["status"] == "done", job.get("error")
        assert job["live_stats"]["detected"] == 1
        assert job["total_frames"] == 1
    finally:
        import shutil

        if job.get("dataset_id"):
            shutil.rmtree(PROJECT_ROOT / "data" / "uploaded_batches" / job["dataset_id"], ignore_errors=True)
