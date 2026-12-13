"""Tests for the Colab auto-resume notebook (data build, resume logic, shard resume, handoff contract).

The notebook's code cells are executed outside Colab: "Google Drive" becomes a temp folder,
a fake Kaggle BDD100K zip (2018 label format: person/bike/motor) replaces the download,
and GPU-only parts (YOLO/SAHI inference) are replaced by fakes.
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.data.bdd100k_parser import parse_bdd100k_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "notebooks" / "M13_Colab_Data_Train_AutoResume.ipynb"
CATS_2018 = ["person", "rider", "car", "truck", "bus", "bike", "motor", "traffic light", "traffic sign"]


def _cells(kind: str = "code") -> list[str]:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == kind]


def _load_notebook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides) -> dict:
    monkeypatch.setenv("M13_DRIVE_ROOT", str(tmp_path / "drive"))
    monkeypatch.setenv("M13_LOCAL_ROOT", str(tmp_path / "local"))
    ns: dict = {"__name__": "m13_notebook_under_test"}
    for src in _cells():
        if src.lstrip().startswith("# [STAGE-RUN]"):
            continue
        exec(compile(src, str(NB_PATH), "exec"), ns)
        if src.lstrip().startswith("# [CONFIG]"):
            ns.update(overrides)
    return ns


def _jpeg_bytes() -> bytes:
    img = Image.new("RGB", (1280, 720))
    px = img.load()
    for x in range(0, 1280, 8):
        for y in range(0, 720, 8):
            px[x, y] = (x % 255, y % 255, (x + y) % 255)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _make_items(split: str, n: int, rng: random.Random) -> list[dict]:
    items = []
    for i in range(n + 1):
        labels = []
        for k in range(rng.randint(3, 8)):
            x1, y1 = rng.uniform(0, 1100), rng.uniform(300, 600)
            labels.append(
                {
                    "id": 5000 + k,
                    "category": rng.choice(CATS_2018),
                    "attributes": {"occluded": rng.random() < 0.3, "truncated": False, "trafficLightColor": "none"},
                    "manualShape": True,
                    "box2d": {
                        "x1": x1,
                        "y1": y1,
                        "x2": min(1280.0, x1 + rng.uniform(20, 160)),
                        "y2": min(720.0, y1 + rng.uniform(20, 110)),
                    },
                }
            )
        labels.append(
            {"id": 1, "category": "drivable area", "poly2d": [{"vertices": [[0, 700], [1280, 700]], "closed": True}]}
        )
        labels.append(
            {"id": 2, "category": "lane", "poly2d": [{"vertices": [[600, 720], [640, 400]], "closed": False}]}
        )
        name = f"{split}_missing.jpg" if i == n else f"{split}_{i:04d}.jpg"
        items.append(
            {
                "name": name,
                "attributes": {
                    "weather": rng.choice(["clear", "rainy", "overcast"]),
                    "scene": "city street",
                    "timeofday": rng.choice(["daytime", "night", "dawn/dusk"]),
                },
                "timestamp": 10000,
                "labels": labels,
            }
        )
    return items


def _make_fake_kaggle_zip(path: Path, n_train: int = 40, n_val: int = 90) -> None:
    rng = random.Random(0)
    jpg = _jpeg_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for split, n in (("train", n_train), ("val", n_val)):
            items = _make_items(split, n, rng)
            for it in items:
                if "missing" not in it["name"]:
                    zf.writestr(f"bdd100k/bdd100k/images/100k/{split}/{it['name']}", jpg)
            zf.writestr(f"bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_{split}.json", json.dumps(items))
        zf.writestr("bdd100k/bdd100k/images/100k/test/test_0001.jpg", jpg)


SMALL_CFG = dict(N_TRAIN=20, N_YOLO_VAL=10, N_BENCHMARK=60, DELETE_RAW_AFTER_BUILD=False, PRED_SHARD_SIZE=10)


def test_notebook_is_valid_and_all_cells_compile() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    for src in _cells():
        compile(src, str(NB_PATH), "exec")


@pytest.mark.parametrize("use_ijson", [True, False])
def test_data_stage_builds_yolo_and_benchmark_and_skips_on_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_ijson: bool
) -> None:
    if not use_ijson:
        monkeypatch.setitem(sys.modules, "ijson", None)  # force json.load fallback
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG)
    _make_fake_kaggle_zip(ns["RAW_ZIP"])

    ns["run_data_stage"]()
    assert ns["is_done"]("build_datasets")
    yolo_zip, bench_zip = ns["YOLO_ZIP_DRIVE"], ns["BENCH_ZIP_DRIVE"]
    assert yolo_zip.exists() and bench_zip.exists() and ns["MANIFEST_DRIVE"].exists()

    # YOLO pack: resized images + valid normalized labels, person/bike/motor mapped to ids
    with zipfile.ZipFile(yolo_zip) as zf:
        names = zf.namelist()
        train_imgs = [n for n in names if n.startswith("images/train/")]
        val_imgs = [n for n in names if n.startswith("images/val/")]
        assert len(train_imgs) == 20 and len(val_imgs) == 10
        with Image.open(io.BytesIO(zf.read(train_imgs[0]))) as im:
            assert im.size == (640, 360)
        all_ids = set()
        for n in names:
            if n.startswith("labels/") and n.endswith(".txt"):
                for line in zf.read(n).decode().splitlines():
                    cls, *coords = line.split()
                    all_ids.add(int(cls))
                    assert all(0.0 <= float(v) <= 1.0 for v in coords)
        assert all_ids <= set(range(10))
        assert {0, 6, 7} <= all_ids  # pedestrian(person), motorcycle(motor), bicycle(bike)
        assert not any("missing" in n for n in names)

    # Benchmark pack: original 1280x720, normalized names, sorted cvat_frame, disjoint from YOLO val
    extract = tmp_path / "vinh_data"
    with zipfile.ZipFile(bench_zip) as zf:
        zf.extractall(extract)
    items = json.loads((extract / "annotations_clean.json").read_text())
    assert len(items) == 60
    assert [it["name"] for it in items] == sorted(it["name"] for it in items)
    assert [it["cvat_frame"] for it in items] == list(range(60))
    cats = {lab["category"] for it in items for lab in it["labels"]}
    assert cats <= set(ns["CLASS_NAMES"]) and "person" not in cats
    yolo_val_names = {Path(n).name for n in val_imgs}
    assert not yolo_val_names & {it["name"] for it in items}
    frames = parse_bdd100k_json(extract / "annotations_clean.json", images_dir=extract / "images_subset_2k")
    assert len(frames) == 60 and all(len(f.annotations) >= 2 for f in frames)
    assert frames[0].image_path is not None

    # Re-run ("Run all" after a disconnect) must skip without rebuilding
    mtime_before = yolo_zip.stat().st_mtime
    ns["run_data_stage"]()
    assert yolo_zip.stat().st_mtime == mtime_before


def test_prediction_shards_resume_after_disconnect_and_match_vinh_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG)
    _make_fake_kaggle_zip(ns["RAW_ZIP"])
    ns["run_data_stage"]()

    calls: list[str] = []
    state = {"fail_armed": True, "gt": None}

    def fake_predict(img_path, image_id, yolo_model, sahi_model):
        if state["gt"] is None:
            gt_items = json.loads((ns["BENCH_LOCAL"] / "annotations_clean.json").read_text())
            state["gt"] = {it["name"]: it for it in gt_items}
        calls.append(image_id)
        if state["fail_armed"] and len(calls) == 16:
            state["fail_armed"] = False
            raise RuntimeError("Simulated Colab disconnect")
        rows = []
        for k, lbl in enumerate(state["gt"][image_id]["labels"], start=1):
            b = lbl["box2d"]
            rows.append(
                {
                    "image_id": image_id,
                    "pred_id": k,
                    "category": lbl["category"],
                    "x1": b["x1"] + 1,
                    "y1": b["y1"] + 1,
                    "x2": b["x2"] - 1,
                    "y2": b["y2"] - 1,
                    "confidence": 0.9,
                    "source": "full",
                    "class_probs_json": json.dumps({lbl["category"]: 0.9}),
                }
            )
        return rows

    ns["load_inference_models"] = lambda: (None, None)
    ns["predict_one_image"] = fake_predict

    with pytest.raises(RuntimeError, match="Simulated Colab disconnect"):
        ns["predict_benchmark"]()
    shards = sorted(ns["D_PRED_SHARDS"].glob("shard_*.parquet"))
    assert [p.name for p in shards] == ["shard_0000.parquet"]
    assert not ns["is_done"]("predict")
    assert ns["load_state"]()["predict"]["shards_done"] == 1

    ns["predict_benchmark"]()  # resume
    assert ns["is_done"]("predict")
    assert len(list(ns["D_PRED_SHARDS"].glob("shard_*.parquet"))) == 6
    first_shard_names = sorted(state["gt"])[:10]
    assert all(calls.count(n) == 1 for n in first_shard_names)  # shard 0 never recomputed

    preds = pd.read_parquet(ns["PRED_PARQUET_DRIVE"])
    assert list(preds.columns) == ns["PRED_COLUMNS"]
    assert preds["image_id"].nunique() == 60

    # Changing shard size between runs must be refused (protects resume consistency)
    ns["PRED_SHARD_SIZE"] = 7
    state_now = ns["load_state"]()
    state_now["predict"]["done"] = False
    ns["save_state"](state_now)
    with pytest.raises(RuntimeError, match="PRED_SHARD_SIZE"):
        ns["predict_benchmark"]()

    # Handoff contract: Vinh's real-data pipeline consumes the files unchanged
    from src.cli import run_full_benchmark_pipeline

    vinh_data = tmp_path / "vinh" / "data"
    with zipfile.ZipFile(ns["BENCH_ZIP_DRIVE"]) as zf:
        zf.extractall(vinh_data)
    (vinh_data / "model_predictions.parquet").write_bytes(ns["PRED_PARQUET_DRIVE"].read_bytes())
    summary = run_full_benchmark_pipeline(
        n_frames=60,
        error_rate=0.25,
        data_dir=vinh_data,
        output_dir=tmp_path / "vinh" / "outputs",
        seed=42,
        use_real_data=True,
    )
    assert summary["n_frames"] == 60
    queue = json.loads((tmp_path / "vinh" / "outputs" / "ranked_review_queue.json").read_text())
    assert len(queue) == 60 and queue[0]["risk_score"] >= queue[-1]["risk_score"]


def test_train_resume_decision_and_drive_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG)
    epoch = {"v": 0}
    ns["ckpt_epoch"] = lambda path: epoch["v"]

    assert ns["decide_train_action"]() == ("fresh", None)

    drive_w = ns["DRIVE_RUN"] / "weights"
    drive_w.mkdir(parents=True)
    (drive_w / "last.pt").write_bytes(b"epoch-5-checkpoint")
    (drive_w / "last.pt.partial").write_bytes(b"half-written")
    (ns["DRIVE_RUN"] / "results.csv").write_text("epoch,map50\n1,0.1\n2,0.2\n")
    epoch["v"] = 4
    action, path = ns["decide_train_action"]()
    assert action == "resume" and path == ns["LOCAL_RUN"] / "weights" / "last.pt"
    assert path.read_bytes() == b"epoch-5-checkpoint"
    assert not (ns["LOCAL_RUN"] / "weights" / "last.pt.partial").exists()

    epoch["v"] = -1
    assert ns["decide_train_action"]()[0] == "finished"

    local_w = ns["LOCAL_RUN"] / "weights"
    (local_w / "best.pt").write_bytes(b"best-v1")
    assert ns["sync_run_to_drive"]() >= 1
    assert (drive_w / "best.pt").read_bytes() == b"best-v1"
    assert ns["sync_run_to_drive"]() == 0  # nothing changed -> nothing copied

    time.sleep(1.1)
    (local_w / "last.pt").write_bytes(b"epoch-6-checkpoint-longer")
    assert ns["sync_run_to_drive"]() == 1
    assert (drive_w / "last.pt").read_bytes() == b"epoch-6-checkpoint-longer"
    assert ns["_count_epochs_logged"]() == 2


def test_kaggle_credentials_new_token_and_legacy_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG)

    with pytest.raises(RuntimeError, match="Kaggle"):
        ns["setup_kaggle_credentials"]()

    (ns["DRIVE"] / "kaggle_token.txt").write_text("  test-token-123\n")
    ns["setup_kaggle_credentials"]()
    import os

    assert os.environ["KAGGLE_API_TOKEN"] == "test-token-123"
    assert (tmp_path / "home" / ".kaggle" / "access_token").read_text() == "test-token-123"

    monkeypatch.delenv("KAGGLE_API_TOKEN")
    (ns["DRIVE"] / "kaggle_token.txt").unlink()
    (ns["DRIVE"] / "kaggle.json").write_text(json.dumps({"username": "bang", "key": "abc"}))
    ns["setup_kaggle_credentials"]()
    assert os.environ["KAGGLE_USERNAME"] == "bang" and os.environ["KAGGLE_KEY"] == "abc"


def test_phase2_full_dataset_and_cross_account_safeguards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # P2_N_TRAIN=0 must take 100% of all valid labeled train images (all 40 in fake zip) at 768px
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG, P2_N_TRAIN=0, P2_IMG_MAX_SIDE=768)

    # Cross-account safety guard: before state exists, requiring existing progress must raise clear guide
    with pytest.raises(RuntimeError, match="KHÓA AN TOÀN"):
        ns["verify_drive_continuity"](require_existing=True)

    _make_fake_kaggle_zip(ns["RAW_ZIP"], n_train=40, n_val=90)
    ns["run_data_stage"]()
    ns["verify_drive_continuity"](require_existing=True)  # passes once pipeline_state.json exists!
    bench_zip_mtime = ns["BENCH_ZIP_DRIVE"].stat().st_mtime

    ns["run_p2_data_stage"]()
    assert ns["is_done"]("build_p2_dataset")
    with zipfile.ZipFile(ns["YOLO_ZIP_DRIVE"]) as zf:
        p1_val = sorted(Path(n).name for n in zf.namelist() if n.startswith("images/val/"))
    with zipfile.ZipFile(ns["P2_YOLO_ZIP_DRIVE"]) as zf:
        names = zf.namelist()
        p2_val = sorted(Path(n).name for n in names if n.startswith("images/val/"))
        p2_train = [n for n in names if n.startswith("images/train/")]
        with Image.open(io.BytesIO(zf.read(p2_train[0]))) as im:
            assert im.size == (768, 432)
        label_files = [n for n in names if n.startswith("labels/train/")]
        assert len(label_files) == len(p2_train)
    assert p2_val == p1_val  # same val set -> fair comparison
    assert len(p2_train) == 40  # 100% of all 40 valid train images!
    assert not set(p2_val) & ns["_benchmark_names"]()
    assert ns["BENCH_ZIP_DRIVE"].stat().st_mtime == bench_zip_mtime  # Vinh's benchmark untouched

    # Dual-session heartbeat lock prevents 2 Colab accounts overwriting checkpoints simultaneously
    ns["WORKER_LOCK_FILE"].write_text(json.dumps({"session_id": "other-colab-vm-pid999", "heartbeat_ts": time.time()}))
    with pytest.raises(RuntimeError, match="phiên Colab khác"):
        ns["acquire_or_refresh_worker_lock"]("train_p2")

    # Stale lock (> 12 min old) allows seamless takeover on new account
    ns["WORKER_LOCK_FILE"].write_text(
        json.dumps({"session_id": "other-colab-vm-pid999", "heartbeat_ts": time.time() - 900})
    )
    ns["acquire_or_refresh_worker_lock"]("train_p2")
    ns["release_worker_lock"]()
    assert not ns["WORKER_LOCK_FILE"].exists()


@pytest.mark.parametrize("p2_better", [False, True])
def test_promote_phase2_only_when_better(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, p2_better: bool) -> None:
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG)
    for stage in ("build_datasets", "train", "evaluate", "predict", "export_openvino", "build_p2_dataset", "train_p2"):
        ns["mark_done"](stage)
    ns["BEST_PT_DRIVE"].write_bytes(b"phase1-model")
    (ns["DRIVE_RUN"] / "weights").mkdir(parents=True)
    (ns["DRIVE_RUN"] / "weights" / "best.pt").write_bytes(b"phase1-model")
    (ns["DRIVE_RUN_P2"] / "weights").mkdir(parents=True)
    (ns["DRIVE_RUN_P2"] / "weights" / "best.pt").write_bytes(b"phase2-model")
    ns["METRICS_DRIVE"].write_text('{"map50": 0.508}')
    (ns["D_PRED_SHARDS"] / "shard_0000.parquet").write_bytes(b"old")

    ns["restore_p2_dataset"] = lambda: tmp_path / "fake.yaml"
    scores = {"cmp_phase1": 0.286, "cmp_phase2": 0.33 if p2_better else 0.27}
    seen = []

    def fake_val(weights, data_yaml, imgsz, batch, name):
        seen.append((Path(weights).read_bytes(), imgsz, name))
        s = scores[name]
        return {"map50": s + 0.2, "map50_95": s, "precision": 0.7, "recall": 0.5}

    ns["_val_metrics"] = fake_val
    ns["promote_p2"]()

    assert (b"phase1-model", 640, "cmp_phase1") in seen and (b"phase2-model", 768, "cmp_phase2") in seen
    cmp = json.loads(ns["P2_COMPARISON_DRIVE"].read_text())
    assert cmp["promoted"] is p2_better
    state = ns["load_state"]()
    assert state["promote_p2"]["done"]
    if p2_better:
        assert ns["BEST_PT_DRIVE"].read_bytes() == b"phase2-model"
        assert ns["BEST_PHASE1_DRIVE"].read_bytes() == b"phase1-model"
        assert ns["METRICS_PHASE1_DRIVE"].exists()
        assert not any(s in state for s in ("evaluate", "predict", "export_openvino"))  # will rerun
        assert list(ns["DRIVE"].glob("predictions_shards_backup_*"))
        assert ns["active_infer_imgsz"]() == 768 and ns["is_promoted"]()
        assert ns["get_best_weights"]().read_bytes() == b"phase2-model"
    else:
        assert ns["BEST_PT_DRIVE"].read_bytes() == b"phase1-model"
        assert all(state[s]["done"] for s in ("evaluate", "predict", "export_openvino"))
        assert ns["active_infer_imgsz"]() == 640 and not ns["is_promoted"]()
        assert ns["get_best_weights"]().read_bytes() == b"phase1-model"

    ns["promote_p2"]()  # rerun -> skipped, nothing re-evaluated
    assert len(seen) == 2


def test_reset_stage_backs_up_instead_of_deleting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_notebook(tmp_path, monkeypatch, **SMALL_CFG)
    ns["mark_done"]("build_datasets", n=1)
    ns["mark_done"]("train")
    ns["mark_done"]("predict")
    (ns["DRIVE_RUN"] / "weights").mkdir(parents=True)
    (ns["DRIVE_RUN"] / "weights" / "last.pt").write_bytes(b"x")
    (ns["D_PRED_SHARDS"] / "shard_0000.parquet").write_bytes(b"y")

    ns["reset_stage"]("train")
    state = ns["load_state"]()
    assert "build_datasets" in state and "train" not in state and "predict" not in state
    assert not ns["DRIVE_RUN"].exists()
    assert list(ns["D_RUNS"].glob(f"{ns['RUN_NAME']}_backup_*"))
    assert list(ns["DRIVE"].glob("predictions_shards_backup_*"))
    assert ns["D_PRED_SHARDS"].exists() and not any(ns["D_PRED_SHARDS"].iterdir())
