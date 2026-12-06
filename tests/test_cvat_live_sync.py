"""Unit tests for live CVAT Task creation, real data pull, CCCL audit, and CVAT Issue push."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

from PIL import Image

from src.config import BDD100K_CLASSES, load_config
from src.cvat_bridge import live_sync
from src.cvat_bridge.live_sync import (
    CVATConnectionConfig,
    audit_cvat_frames_and_build_queue,
    build_cvat_import_zip,
    build_cvat_label_specs,
    create_cvat_task_with_real_data,
    pull_cvat_job_as_frames,
    push_suspect_issues_to_cvat,
)
from src.schemas import (
    BBoxAnnotation,
    FrameRecord,
    ModelPrediction,
    RankedFrameResult,
    SuspectRegion,
)


def _make_fake_jpg(path: Path) -> Path:
    im = Image.new("RGB", (640, 360), color=(110, 120, 130))
    im.save(path, format="JPEG")
    return path


def test_build_cvat_label_specs_covers_all_bdd100k_classes() -> None:
    specs = build_cvat_label_specs()
    assert [s.name for s in specs] == BDD100K_CLASSES
    for s in specs:
        attr_names = {a.name for a in s.attributes}
        assert {"occluded", "truncated"}.issubset(attr_names)


def test_create_cvat_task_and_build_zip_with_real_images(monkeypatch, tmp_path: Path) -> None:
    img1 = _make_fake_jpg(tmp_path / "street_001.jpg")
    img2 = _make_fake_jpg(tmp_path / "street_002.jpg")
    frames = [
        FrameRecord(
            image_id="street_001.jpg",
            cvat_frame=0,
            width=640,
            height=360,
            image_path=str(img1),
            annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[50, 100, 200, 220])],
        ),
        FrameRecord(
            image_id="street_002.jpg",
            cvat_frame=1,
            width=640,
            height=360,
            image_path=str(img2),
            annotations=[BBoxAnnotation(ann_id=2, category="pedestrian", bbox=[300, 140, 340, 260], occluded=True)],
        ),
    ]

    zip_file = build_cvat_import_zip(frames, tmp_path / "export.zip")
    with zipfile.ZipFile(zip_file, "r") as zf:
        names = set(zf.namelist())
        assert "annotations.xml" in names
        assert "images/street_001.jpg" in names
        assert "images/street_002.jpg" in names

    captured: dict[str, object] = {}

    class FakeTask:
        id = 777

        def get_jobs(self):
            return [SimpleNamespace(id=888)]

    class FakeTasksRepo:
        def create_from_data(self, spec, resources, **kwargs):
            captured["spec_name"] = spec.name
            captured["resources"] = [Path(r).name for r in resources]
            captured["annotation_format"] = kwargs.get("annotation_format")
            return FakeTask()

    class FakeClient:
        tasks = FakeTasksRepo()

        def close(self) -> None:
            pass

    monkeypatch.setattr("cvat_sdk.make_client", lambda **kw: FakeClient())
    conn = CVATConnectionConfig(base_url="https://app.cvat.ai", api_token="tok_123")
    res = create_cvat_task_with_real_data(conn, "Real_BDD_Task", frames, upload_annotations=True)
    assert res["task_id"] == 777
    assert res["job_id"] == 888
    assert res["n_frames"] == 2
    assert res["cvat_url"] == "https://app.cvat.ai/tasks/777/jobs/888"
    assert captured["resources"] == ["street_001.jpg", "street_002.jpg"]
    assert captured["annotation_format"] == "CVAT 1.1"


def test_pull_cvat_job_audit_and_push_issues_with_dedup(monkeypatch, tmp_path: Path) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(130, 130, 130)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    created_requests: list[object] = []

    class FakeTask:
        id = 55

        def get_labels(self):
            return [
                SimpleNamespace(
                    id=10,
                    name="car",
                    attributes=[SimpleNamespace(id=1, name="truncated"), SimpleNamespace(id=2, name="occluded")],
                ),
                SimpleNamespace(id=11, name="truck", attributes=[]),
            ]

    class FakeJob:
        id = 99
        start_frame = 0

        def get_frames_info(self):
            return [SimpleNamespace(frame=0, name="real_cvat_0.jpg", width=640, height=360)]

        def get_annotations(self):
            shape = SimpleNamespace(
                id=401,
                type="rectangle",
                label_id=11,  # labeled as truck instead of car
                frame=0,
                occluded=False,
                points=[120.0, 150.0, 260.0, 240.0],
                attributes=[SimpleNamespace(spec_id=1, value="false")],
            )
            return SimpleNamespace(shapes=[shape])

        def get_issues(self):
            return [
                SimpleNamespace(
                    id=1,
                    frame=0,
                    position=[10.0, 10.0, 20.0, 20.0],
                    resolved=False,
                    message="[SpotlightQC | EXISTING | LOW] Old note",
                )
            ]

        def get_frame(self, frame_id: int, quality: str = "original"):
            return io.BytesIO(jpg_bytes)

    class FakeIssuesApi:
        def create(self, req):
            created_requests.append(req)
            return SimpleNamespace(id=900 + len(created_requests)), None

    class FakeClient:
        tasks = SimpleNamespace(retrieve=lambda tid: FakeTask())
        jobs = SimpleNamespace(retrieve=lambda jid: FakeJob())
        api_client = SimpleNamespace(issues_api=FakeIssuesApi())

        def close(self) -> None:
            pass

    monkeypatch.setattr("cvat_sdk.make_client", lambda **kw: FakeClient())
    conn = CVATConnectionConfig(base_url="https://cvat.edufun.ai", username="u", password="p")

    frames, existing = pull_cvat_job_as_frames(
        conn,
        task_id=55,
        job_id=99,
        cache_dir=tmp_path / "cache",
        local_images_dir=tmp_path / "empty_local",
        download_missing_images=True,
    )
    assert len(frames) == 1
    assert frames[0].image_id == "real_cvat_0.jpg"
    assert frames[0].cvat_frame == 0
    assert frames[0].annotations[0].ann_id == 401
    assert frames[0].annotations[0].category == "truck"
    assert Path(frames[0].image_path).exists()
    assert len(existing) == 1

    # Mock predictions -> run audit_cvat_frames_and_build_queue -> verify CVAT URL and caught errors
    frames[0].predictions = [
        ModelPrediction(
            pred_id=1,
            category="car",
            bbox=[121.0, 151.0, 259.0, 239.0],
            confidence=0.92,
            class_probs={"car": 0.92, "truck": 0.03, "__votes__": 2.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
            source="full",
        )
    ]
    cfg = load_config()
    _, queue, _, _ = audit_cvat_frames_and_build_queue(
        frames,
        config=cfg,
        task_id=55,
        job_id=99,
        base_url="https://cvat.edufun.ai",
    )
    assert queue[0].cvat_url == "https://cvat.edufun.ai/tasks/55/jobs/99?frame=0"
    assert any(r.issue_type == "CLASS_CONFUSION" for r in queue[0].reasons)

    # Push queue issues to CVAT + check duplicate skip on second push
    push_res = push_suspect_issues_to_cvat(conn, job_id=99, queue_items=queue, min_risk_score=0.0)
    assert push_res["created_count"] >= 1
    assert created_requests[0].frame == 0
    assert created_requests[0].job == 99
    assert len(created_requests[0].position) == 4

    # Also test duplicate prevention when the exact message already exists on CVAT
    dup_q = [
        RankedFrameResult(
            rank=1,
            image_id="real_cvat_0.jpg",
            cvat_frame=0,
            risk_score=80.0,
            raw_prob=0.80,
            priority_tier="CRITICAL",
            estimated_manual_sec=16.0,
            estimated_spotlight_sec=8.0,
            cvat_url="https://cvat.edufun.ai/tasks/55/jobs/99?frame=0",
            reasons=[
                SuspectRegion(
                    issue_type="EXISTING",
                    severity="LOW",
                    risk_contribution=10.0,
                    bbox_hint=[10.0, 10.0, 20.0, 20.0],
                    annotation_id=None,
                    target_class="car",
                    pattern_key="EXISTING",
                    message_vi="Old note",
                )
            ],
        )
    ]
    dup_res = push_suspect_issues_to_cvat(
        conn, job_id=99, queue_items=dup_q, min_risk_score=0.0, include_severities={"LOW"}
    )
    assert dup_res["created_count"] == 0
    assert dup_res["skipped_duplicate"] == 1
