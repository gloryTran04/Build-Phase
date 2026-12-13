"""End-to-end tests for the FastAPI backend of the web app.

The bundled sample task (examples/sample_task_100) is always available, so the core API
flow runs everywhere, CI included. Tests on the 2,000-frame datasets run only when data/
has been downloaded.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.server import app
from src.config import PROJECT_ROOT
from src.workspace import ALL_12_DETECTOR_SPECS, get_workspace_manager


def _requires_dataset(dataset_id: str) -> pytest.MarkDecorator:
    available = dataset_id in get_workspace_manager().dataset_specs
    return pytest.mark.skipif(not available, reason=f"dataset '{dataset_id}' not downloaded into data/")


def test_sample_task_summary_budgets_and_ground_truth() -> None:
    client = TestClient(app)
    assert client.get("/api/health").json()["ok"] is True
    sw = client.post("/api/datasets/switch", json={"dataset_id": "sample_task_100"})
    assert sw.status_code == 200

    summary = client.get("/api/workspace/summary?slice_mode=top_pct&budget_pct=20").json()
    assert summary["dataset"]["total_frames"] == 100
    assert summary["dataset"]["has_ground_truth"] is True
    assert summary["slice"]["frames_in_slice"] == 20
    assert {r["code"] for r in summary["detector_audit"]} == {d["code"] for d in ALL_12_DETECTOR_SPECS}
    # The ranked queue must beat random review (20% budget -> 20% of errors expected).
    assert summary["slice"]["ground_truth_metrics"]["recall_pct"] > 20.0

    page = client.get("/api/frames?slice_mode=top_pct&budget_pct=20&page_size=5").json()
    scores = [it["risk_score"] for it in page["items"]]
    assert scores == sorted(scores, reverse=True)
    img = client.get(f"/api/images/{page['items'][0]['image_id']}")
    assert img.status_code == 200 and len(img.content) > 5000


@_requires_dataset("team_6class_2k")
def test_webapp_datasets_and_12_detectors_summary() -> None:
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    ds_resp = client.get("/api/datasets").json()
    ds_ids = {d["dataset_id"] for d in ds_resp["datasets"]}
    assert "team_6class_2k" in ds_ids
    assert "eval_2k_benchmark" in ds_ids

    client.post("/api/datasets/switch", json={"dataset_id": "team_6class_2k"})
    summary = client.get("/api/workspace/summary?slice_mode=top_pct&budget_pct=20").json()
    assert summary["dataset"]["total_frames"] == 2000
    assert set(summary["dataset"]["annotators"]) >= {"bang", "chau", "giang", "thai", "vinh"}
    assert summary["slice"]["frames_in_slice"] == 400
    assert len(summary["detector_audit"]) == 12
    audit_codes = {r["code"] for r in summary["detector_audit"]}
    assert audit_codes == {d["code"] for d in ALL_12_DETECTOR_SPECS}

    # Verify flexible budget modes
    auto_sum = client.get("/api/workspace/summary?slice_mode=auto_stop&budget_pct=20").json()
    assert 100 <= auto_sum["slice"]["frames_in_slice"] <= 2000
    b30_sum = client.get("/api/workspace/summary?slice_mode=top_pct&budget_pct=30").json()
    assert b30_sum["slice"]["frames_in_slice"] == 600


def test_webapp_live_box_editing_smart_fix_and_exports() -> None:
    client = TestClient(app)
    dataset_id = "team_6class_2k" if "team_6class_2k" in get_workspace_manager().dataset_specs else "sample_task_100"
    client.post("/api/datasets/switch", json={"dataset_id": dataset_id})

    frames = client.get("/api/frames?slice_mode=top_pct&budget_pct=20&page_size=5").json()
    assert len(frames["items"]) > 0
    top_frame = frames["items"][0]
    iid = top_frame["image_id"]

    # Stream real 1280x720 HD JPEG
    img_res = client.get(f"/api/images/{iid}")
    assert img_res.status_code == 200
    assert len(img_res.content) > 5000

    detail = client.get(f"/api/frames/{iid}").json()
    orig_score = detail["risk_score"]
    assert orig_score > 50.0
    assert len(detail["reasons"]) >= 1

    # Apply All Smart Fixes and verify live real Python rescoring drops risk score
    fix_res = client.post(
        f"/api/frames/{iid}/smart-fix",
        json={"reason_index": None, "budget_pct": 20.0},
    )
    assert fix_res.status_code == 200
    fix_payload = fix_res.json()
    assert fix_payload["rescore"]["new_risk_score"] < orig_score
    assert fix_payload["frame"]["is_edited"] is True

    # Test manual bounding-box edit persistence via PUT /annotations
    edited_boxes = list(fix_payload["frame"]["annotations"])
    edited_boxes.append(
        {
            "ann_id": 99901,
            "category": "car",
            "bbox": [120.0, 260.0, 240.0, 360.0],
            "occluded": True,
            "truncated": False,
        }
    )
    put_res = client.put(
        f"/api/frames/{iid}/annotations",
        json={"annotations": edited_boxes, "mark_frame_verified": True, "budget_pct": 20.0},
    )
    assert put_res.status_code == 200
    assert any(b["ann_id"] == 99901 for b in put_res.json()["frame"]["annotations"])

    # Verify exports include cleaned annotations
    exp_json = client.get("/api/export/bdd100k_json?scope=edited")
    assert exp_json.status_code == 200
    assert b"99901" in exp_json.content

    exp_xml = client.get("/api/export/cvat_xml?scope=edited")
    assert exp_xml.status_code == 200
    assert b"<annotations>" in exp_xml.content

    exp_yolo = client.get("/api/export/yolo_zip?scope=edited")
    assert exp_yolo.status_code == 200
    assert len(exp_yolo.content) > 100

    exp_csv = client.get("/api/export/triage_csv?scope=slice&budget_pct=15")
    assert exp_csv.status_code == 200
    assert b"image_id,cvat_frame,risk_score" in exp_csv.content

    # Reset back to original state so workspace remains clean
    rst = client.post(f"/api/frames/{iid}/reset?budget_pct=20")
    assert rst.status_code == 200
    assert rst.json()["frame"]["is_edited"] is False


@_requires_dataset("eval_2k_benchmark")
def test_webapp_upload_real_cvat_xml_and_benchmark_switch() -> None:
    client = TestClient(app)
    sample_xml = PROJECT_ROOT / "data" / "sample_cvat_export.xml"
    if sample_xml.exists():
        with sample_xml.open("rb") as fh:
            up = client.post(
                "/api/batch/upload",
                files={"file": ("sample_cvat_export.xml", fh, "application/xml")},
            )
        assert up.status_code == 200
        assert up.json()["total_frames"] > 0

    # Switch to Val 2k Benchmark and verify Ground-Truth Recall metrics
    sw = client.post("/api/datasets/switch", json={"dataset_id": "eval_2k_benchmark"})
    assert sw.status_code == 200
    bench_sum = client.get("/api/workspace/summary?slice_mode=top_pct&budget_pct=20").json()
    assert bench_sum["dataset"]["has_ground_truth"] is True
    assert bench_sum["slice"]["ground_truth_metrics"]["recall_pct"] >= 65.0

    # Return default active dataset to Vinh's 2,000-frame 6-class team CVAT bundle
    client.post("/api/datasets/switch", json={"dataset_id": "team_6class_2k"})
