"""Automated tests for notebooks/M13_Colab_2K_DA_Ensemble_AutoResume.ipynb (compile + fault-injection resume)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

NB_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "M13_Colab_2K_DA_Ensemble_AutoResume.ipynb"


def _load_notebook_namespace() -> dict:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__colab_da_test__", "IN_COLAB": False}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.lstrip().startswith(("# [CONFIG]", "# [DEFS]")):
            exec(compile(src, f"<{cell['id']}>", "exec"), ns)
    return ns


def test_da_notebook_json_and_all_code_cells_compile() -> None:
    assert NB_PATH.exists()
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for c in code_cells:
        compile("".join(c["source"]), f"<{c['id']}>", "exec")


def test_da_notebook_auto_resume_ledger_and_multi_account_lock(tmp_path: Path) -> None:
    ns = _load_notebook_namespace()
    AutoResumeLedger = ns["AutoResumeLedger"]

    run_dir = tmp_path / "M13_Runs" / "vinh_da_ensemble_2k"
    acc1 = AutoResumeLedger(run_dir, stale_seconds=60)
    acc1.acquire_lock()
    acc1.record_epoch("yolo26m_da", completed_epoch=17, total_epochs=40, metrics={"mAP50": 0.61})

    # Second account trying to start immediately while Account 1 heartbeat is fresh must be blocked!
    acc2 = AutoResumeLedger(run_dir, stale_seconds=60)
    with pytest.raises(RuntimeError):
        acc2.acquire_lock()

    # Simulate Account 1 Colab runtime dying -> heartbeat ages past stale_seconds -> Account 2 safely takes over!
    lock_data = json.loads((run_dir / "session_lock.json").read_text(encoding="utf-8"))
    lock_data["heartbeat_ts"] -= 120.0
    (run_dir / "session_lock.json").write_text(json.dumps(lock_data), encoding="utf-8")

    acc2.acquire_lock()
    assert acc2.load_state()["epochs"]["yolo26m_da"]["completed_epochs"] == 17
    dummy_file = tmp_path / "ok.txt"
    dummy_file.write_text("done", encoding="utf-8")
    acc2.mark_stage("stage1", "DONE", {"info": 1})
    assert acc2.is_stage_done("stage1", required_files=[dummy_file])
    acc2.release_lock()


def test_photometric_da_workspace_prep_temp_scaling_and_sharded_resume(tmp_path: Path) -> None:
    ns = _load_notebook_namespace()
    AutoResumeLedger = ns["AutoResumeLedger"]
    prepare_2k_da_workspace = ns["prepare_2k_da_workspace"]
    fit_per_domain_temperatures = ns["fit_per_domain_temperatures"]
    wbf_fuse_multiview_detections = ns["wbf_fuse_multiview_detections"]
    export_predictions_sharded_with_resume = ns["export_predictions_sharded_with_resume"]
    BDD100K_10_CLASSES = ns["BDD100K_10_CLASSES"]

    # 1. Create a mini complete.zip matching the team's 6-class archive layout
    zip_path = tmp_path / "bdd100k_6class_yolo26m_complete.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for sp, n_im in [("train", 6), ("val", 2), ("test", 2)]:
            anns = []
            for idx in range(n_im):
                name = f"{sp}_{idx:02d}.jpg"
                buf_path = tmp_path / name
                Image.new("RGB", (320, 180), color=(150 if idx % 2 == 0 else 35, 145, 140)).save(
                    buf_path, format="JPEG"
                )
                zf.write(buf_path, f"images/{sp}/{name}")
                zf.writestr(f"labels/{sp}/{sp}_{idx:02d}.txt", "0 0.50 0.55 0.25 0.22\n")
                anns.append(
                    {
                        "name": name,
                        "attributes": {
                            "weather": "rainy" if idx == 3 else "clear",
                            "timeofday": "daytime" if idx % 2 == 0 else "night",
                        },
                        "labels": [],
                    }
                )
            zf.writestr(f"annotations/{sp}_bdd100k.json", json.dumps(anns))

    ledger = AutoResumeLedger(tmp_path / "drive_run")
    manifest = prepare_2k_da_workspace(zip_path, tmp_path / "local_ssd", ledger, da_frac=0.50, seed=42)
    assert manifest["photometric_da_synthesized"] >= 1
    assert Path(manifest["yaml_path"]).exists()

    # 2. Verify Per-Domain Temperature Scaling reduces overconfident ECE on Night domain
    overconfident_night = [
        {
            "domain": "night_clear",
            "probs": np.array([0.92, 0.02, 0.02, 0.02, 0.01, 0.01]),
            "true_idx": 0 if k < 16 else 4,  # 53% true accuracy vs 92% raw confidence!
        }
        for k in range(30)
    ]
    temp_res = fit_per_domain_temperatures(overconfident_night, min_domain_samples=20)
    assert temp_res["domain_temperatures"]["night_clear"] > 1.15
    assert temp_res["ece_after_by_domain"]["night_clear"] < temp_res["ece_before_by_domain"]["night_clear"]

    # 3. Verify Sharded 5-View WBF Export & Mid-Run Crash Auto-Resume (Shard 0 skipped on rerun!)
    ds_root = Path(manifest["dataset_root"])
    target_imgs = sorted(
        p
        for sp in ["train", "val", "test"]
        for p in (ds_root / "images" / sp).glob("*.jpg")
        if not p.stem.endswith("_da_nightglare")
    )
    assert len(target_imgs) == 10

    called_images: list[str] = []
    crash_on_fourth = {"armed": True}

    def _fake_5view_predictor(img_p: Path, dom_t: float) -> list[dict]:
        called_images.append(img_p.name)
        if crash_on_fourth["armed"] and len(called_images) == 5:
            raise ConnectionError("Simulated Colab GPU runtime disconnect mid-shard!")
        raw_dets = [
            {
                "view": "yolo_full",
                "category": "car",
                "bbox": [40.0, 60.0, 120.0, 130.0],
                "confidence": 0.88,
                "probs_6": np.array([0.88, 0.02, 0.02, 0.02, 0.04, 0.02]),
            },
            {
                "view": "rtdetr_full",
                "category": "car",
                "bbox": [42.0, 61.0, 118.0, 129.0],
                "confidence": 0.84,
                "probs_6": np.array([0.84, 0.03, 0.02, 0.02, 0.06, 0.03]),
            },
        ]
        return wbf_fuse_multiview_detections(raw_dets, total_views=4, domain_temp=dom_t)

    shards_dir = tmp_path / "drive_run" / "shards"
    final_pq = tmp_path / "drive_run" / "handoff" / "model_predictions.parquet"

    # First run: processes shard 0 (3 images), then crashes inside shard 1!
    with pytest.raises(ConnectionError):
        export_predictions_sharded_with_resume(
            image_paths=target_imgs,
            domain_by_image=manifest["domain_by_image"],
            domain_temps=temp_res["domain_temperatures"],
            predict_single_image_fn=_fake_5view_predictor,
            shards_dir=shards_dir,
            final_parquet_path=final_pq,
            ledger=ledger,
            shard_size=3,
        )
    assert (shards_dir / "shard_0000.parquet").exists()
    shard0_imgs = {p.name for p in sorted(target_imgs, key=lambda p: p.name)[:3]}

    # Second run (Auto-Resume): disarm crash, re-run -> shard 0 MUST NOT be recomputed!
    called_images.clear()
    crash_on_fourth["armed"] = False
    out_pq = export_predictions_sharded_with_resume(
        image_paths=target_imgs,
        domain_by_image=manifest["domain_by_image"],
        domain_temps=temp_res["domain_temperatures"],
        predict_single_image_fn=_fake_5view_predictor,
        shards_dir=shards_dir,
        final_parquet_path=final_pq,
        ledger=ledger,
        shard_size=3,
    )
    assert out_pq.exists()
    assert shard0_imgs.isdisjoint(set(called_images)), "Shard 0 was recomputed instead of auto-resuming!"

    df = pd.read_parquet(out_pq)
    assert len(df) == 10
    probs_sample = json.loads(df.iloc[0]["class_probs_json"])
    assert set(BDD100K_10_CLASSES).issubset(set(probs_sample.keys()))
    assert probs_sample["__votes__"] == 2.0
    assert probs_sample["__has_yolo__"] == 1.0
    assert probs_sample["__has_rtdetr__"] == 1.0
