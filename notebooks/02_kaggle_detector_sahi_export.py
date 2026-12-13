# %% [markdown]
# > ⚠️ BẢN CŨ — đã được thay bằng notebook `M13_Colab_Data_Train_AutoResume.ipynb`
# > (tự lưu lên Google Drive và chạy tiếp khi bị ngắt). Giữ lại để tham khảo.
# # Kaggle Cloud Script 02: YOLOv11 / RT-DETR + SAHI Sliced Inference Exporter
# Runs on free Kaggle T4 GPU -> Exports compact `model_predictions.parquet` (~15 MB) + Intel OpenVINO weights for MacBook i5!
# Install once on Kaggle cell: `!pip install -q ultralytics sahi pyarrow`

# %%
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def run_detector_and_sahi_to_parquet(
    images_dir: str = "/kaggle/working/m13_subset/images_subset_2k",
    weights_path: str = "yolo11m.pt",
    output_parquet: str = "/kaggle/working/model_predictions.parquet",
    export_openvino: bool = True,
) -> str:
    """Run full-frame + SAHI sliced inference and export predictions to SpotlightQC Parquet schema."""
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    from ultralytics import YOLO

    model = YOLO(weights_path)
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=weights_path,
        confidence_threshold=0.25,
        device="cuda:0",
    )

    img_paths = sorted(Path(images_dir).glob("*.jpg"))
    rows: list[dict[str, Any]] = []

    for img_path in img_paths:
        pred_id = 1
        # 1. Full-frame pass
        res_list = model.predict(source=str(img_path), conf=0.15, verbose=False)
        for res in res_list:
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls.item())
                cat = str(names[cls_id])
                conf = float(box.conf.item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                rows.append(
                    {
                        "image_id": img_path.name,
                        "pred_id": pred_id,
                        "category": cat,
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                        "confidence": round(conf, 4),
                        "source": "full",
                        "class_probs_json": json.dumps({cat: round(conf, 4)}),
                    }
                )
                pred_id += 1

        # 2. SAHI 640x640 sliced pass focusing on small distant objects (< 48x48 px)
        sliced = get_sliced_prediction(
            str(img_path),
            sahi_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            verbose=0,
        )
        for obj in sliced.object_prediction_list:
            bx = obj.bbox
            w = bx.maxx - bx.minx
            h = bx.maxy - bx.miny
            if w * h <= 52 * 52:
                cat = str(obj.category.name)
                conf = float(obj.score.value)
                rows.append(
                    {
                        "image_id": img_path.name,
                        "pred_id": pred_id,
                        "category": cat,
                        "x1": round(float(bx.minx), 2),
                        "y1": round(float(bx.miny), 2),
                        "x2": round(float(bx.maxx), 2),
                        "y2": round(float(bx.maxy), 2),
                        "confidence": round(conf, 4),
                        "source": "sahi",
                        "class_probs_json": json.dumps({cat: round(conf, 4)}),
                    }
                )
                pred_id += 1

    df = pd.DataFrame(rows)
    df.to_parquet(output_parquet, index=False)
    print(f"Saved {len(df)} predictions across {len(img_paths)} images -> {output_parquet}")

    if export_openvino:
        ov_path = model.export(format="openvino", imgsz=640, half=True)
        print(f"Exported Intel OpenVINO model for MacBook Core i5 live demo -> {ov_path}")

    return output_parquet


if __name__ == "__main__":
    run_detector_and_sahi_to_parquet()
