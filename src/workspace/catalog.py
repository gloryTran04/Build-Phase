"""Built-in datasets: where their labels, images, predictions and ground truth live on disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, team_predictions_parquet
from src.data.bdd100k_parser import is_downloaded, is_image_file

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

    # 3. Datasets prepared on the prelabel branch and tracked under data/exports
    #    in Git LFS. They are listed only once `git lfs pull` has fetched their files.
    exports = data_dir / "exports"
    dir_200 = exports / "sample_task_200_40err"
    if is_downloaded(dir_200 / "annotations_200_40err.json") and is_downloaded(
        dir_200 / "predictions_200_40err.parquet"
    ):
        specs["sample_task_200_40err"] = {
            "frame_count": 200,
            "label": "200 ảnh (160 sạch + 40 lỗi)",
            "description": "200 ảnh BDD100K 6 lớp: 160 ảnh sạch và 40 ảnh có lỗi đa dạng, kèm đáp án.",
            "json_path": dir_200 / "annotations_200_40err.json",
            "images_dir": dir_200 / "images",
            "parquet_path": dir_200 / "predictions_200_40err.parquet",
            "gt_path": dir_200 / "ground_truth_200_40err.json",
            "clean_ref_json": None,
        }
    bal_dir = exports / "sample_task_1000_20err_balanced"
    bal_json = bal_dir / "annotations_balanced_1000_gt_cleaned.json"
    bal_pq = bal_dir / "predictions_3arch_cccl_wbf_balanced_1000.parquet"
    if is_downloaded(bal_json) and is_downloaded(bal_pq):
        specs["sample_1k_balanced"] = {
            "frame_count": 1000,
            "label": "1.000 ảnh cân bằng (800 sạch + 200 lỗi)",
            "description": "1.000 ảnh BDD100K 6 lớp, đáp án đã rà lại, dự đoán ensemble 3 kiến trúc (WBF).",
            "json_path": bal_json,
            "images_dir": bal_dir / "images",
            "parquet_path": bal_pq,
            "gt_path": bal_dir / "ground_truth_balanced_1000.json",
            "clean_ref_json": None,
        }

    # 4. Bundled 100-frame sample task (80 clean + 20 with errors): ships with the repo,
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


def has_local_images(images_dir: Path | None) -> bool:
    """True if the folder holds at least one real image (not only Git LFS pointers)."""
    if images_dir is None or not Path(images_dir).is_dir():
        return False
    first = next(Path(images_dir).rglob("*.jpg"), None)
    return first is not None and is_image_file(first)
