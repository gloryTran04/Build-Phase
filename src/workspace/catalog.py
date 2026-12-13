"""Built-in datasets: where their labels, images, predictions and ground truth live on disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, team_predictions_parquet

# Opened first when present; otherwise the first available dataset is.
DEFAULT_DATASET_ID = "team_6class_2k"


def builtin_dataset_specs(project_root: Path = PROJECT_ROOT) -> dict[str, dict[str, Any]]:
    """Datasets available on this machine. The sample task ships with the repo; the others need ``data/``."""
    specs: dict[str, dict[str, Any]] = {}
    data_dir = project_root / "data"

    # 1. Team dataset: 2,000 frames labelled on CVAT by five annotators, 6 classes,
    #    with 92,825 YOLO26m-DA + RT-DETR-l ensemble predictions.
    team_json = data_dir / "annotations_team_6class_2k.json"
    team_pq = team_predictions_parquet(data_dir)
    if team_json.exists() and team_pq.exists():
        specs["team_6class_2k"] = {
            "frame_count": 2000,
            "label": "BDD100K 6-Class Team CVAT (2,000 HD) + YOLO26m-DA & RT-DETR-l",
            "description": "2.000 ảnh 1280x720 do 5 thành viên nhóm gán trên CVAT, kèm 92.825 dự đoán ensemble 5 góc nhìn.",
            "json_path": team_json,
            "images_dir": data_dir / "team_6class_2k",
            "parquet_path": team_pq,
            "gt_path": None,
            "clean_ref_json": None,
        }

    # 2. Benchmark: 2,000 BDD100K val frames with injected errors and their ground truth.
    eval_json = (
        data_dir / "annotations_noisy_eval.json"
        if (data_dir / "annotations_noisy_eval.json").exists()
        else data_dir / "annotations_clean.json"
    )
    eval_pq = (
        data_dir / "bang_single_yolo26m_predictions.parquet"
        if (data_dir / "bang_single_yolo26m_predictions.parquet").exists()
        else data_dir / "model_predictions.parquet"
    )
    gt_json = data_dir / "ground_truth_errors.json"
    if eval_json.exists() and eval_pq.exists():
        specs["eval_2k_benchmark"] = {
            "frame_count": 2000,
            "label": "BDD100K Val 2k Benchmark Audit (Ground-Truth Recall@K)",
            "description": "2.000 ảnh BDD100K Val có lỗi cài sẵn và đáp án, dùng để đo Recall@K, Lift và 12 bộ bắt lỗi.",
            "json_path": eval_json,
            "images_dir": data_dir / "images_subset_2k",
            "parquet_path": eval_pq,
            "gt_path": gt_json if gt_json.exists() else None,
            "clean_ref_json": (data_dir / "annotations_clean.json")
            if (data_dir / "annotations_clean.json").exists()
            else None,
        }

    # 3. Bundled 100-frame sample task (80 clean + 20 with errors): ships with the repo,
    #    so a fresh clone serves a working queue before any data is downloaded.
    sample_dir = project_root / "examples" / "sample_task_100"
    if (sample_dir / "annotations.json").exists() and (sample_dir / "predictions.parquet").exists():
        specs["sample_task_100"] = {
            "frame_count": 100,
            "label": "Sample task 100 (80 clean + 20 errors)",
            "description": "100 ảnh BDD100K kèm dự đoán YOLO26m + SAHI và đáp án lỗi, có sẵn trong repo.",
            "json_path": sample_dir / "annotations.json",
            "images_dir": sample_dir / "images",
            "parquet_path": sample_dir / "predictions.parquet",
            "gt_path": sample_dir / "ground_truth.json",
            "clean_ref_json": None,
        }
    return specs
