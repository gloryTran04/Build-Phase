# %% [markdown]
# > ⚠️ BẢN CŨ — đã được thay bằng notebook `M13_Colab_Data_Train_AutoResume.ipynb`
# > (tự lưu lên Google Drive và chạy tiếp khi bị ngắt). Giữ lại để tham khảo.
# # Kaggle Cloud Script 00: Convert BDD100K Train Set & Fine-Tune YOLOv11m (10 Classes)
# **Người phụ trách:** Bằng (Data & Cloud AI Lead)
# **Chạy trên:** Kaggle Notebook (Bật Accelerator: `GPU T4 x2` — Miễn phí 30h/tuần)
# **Đầu vào trên Kaggle:** Add Input -> tìm `solesensei/solesensei_bdd100k`
# **Đầu ra:** Cục trọng số `best.pt` thuộc làu 10 class giao thông BDD100K + biểu đồ `results.png`, `confusion_matrix.png`.

# %%
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import yaml

BDD100K_CLASSES = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(BDD100K_CLASSES)}
# BDD100K 2018 labels on Kaggle use "person/bike/motor" -> map to project class names
CATEGORY_ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}

IMG_W = 1280.0
IMG_H = 720.0


def prepare_yolo_dataset_from_bdd100k(
    train_json: str = "/kaggle/input/solesensei_bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json",
    val_json: str = "/kaggle/input/solesensei_bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json",
    train_img_dir: str = "/kaggle/input/solesensei_bdd100k/bdd100k/bdd100k/images/100k/train",
    val_img_dir: str = "/kaggle/input/solesensei_bdd100k/bdd100k/bdd100k/images/100k/val",
    work_dir: str = "/kaggle/working/bdd100k_yolo",
    n_train: int = 12000,
    n_val: int = 1500,
    seed: int = 42,
) -> str:
    """Convert a stratified subset of BDD100K into Ultralytics YOLO format."""
    rng = random.Random(seed)
    root = Path(work_dir)

    for split, json_path, src_imgs, limit in [
        ("train", train_json, train_img_dir, n_train),
        ("val", val_json, val_img_dir, n_val),
    ]:
        img_out = root / "images" / split
        lbl_out = root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        items = json.loads(Path(json_path).read_text(encoding="utf-8"))
        rng.shuffle(items)
        src_img_root = Path(src_imgs)

        count = 0
        for item in items:
            if count >= limit:
                break
            name = item["name"]
            src_file = src_img_root / name
            if not src_file.exists():
                continue

            yolo_lines: list[str] = []
            for lbl in item.get("labels") or []:
                cat = lbl.get("category", "")
                cat = CATEGORY_ALIASES.get(cat, cat)
                box = lbl.get("box2d")
                if cat not in CLASS_TO_ID or not box:
                    continue
                x1 = max(0.0, min(IMG_W, float(box["x1"])))
                y1 = max(0.0, min(IMG_H, float(box["y1"])))
                x2 = max(0.0, min(IMG_W, float(box["x2"])))
                y2 = max(0.0, min(IMG_H, float(box["y2"])))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    continue
                cx = (x1 + x2) / 2.0 / IMG_W
                cy = (y1 + y2) / 2.0 / IMG_H
                nw = bw / IMG_W
                nh = bh / IMG_H
                yolo_lines.append(f"{CLASS_TO_ID[cat]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            if not yolo_lines:
                continue

            # Symlink image instead of copying to save Kaggle disk & run 10x faster!
            dst_img = img_out / name
            if not dst_img.exists():
                try:
                    dst_img.symlink_to(src_file)
                except OSError:
                    shutil.copy2(src_file, dst_img)

            stem = Path(name).stem
            (lbl_out / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
            count += 1

        print(f"[{split}] Prepared {count} images & YOLO label files.")

    yaml_path = root / "bdd100k_10cls.yaml"
    yaml_data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(BDD100K_CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    return str(yaml_path)


def finetune_yolo11_on_bdd100k(yaml_path: str, epochs: int = 15) -> str:
    """Fine-tune YOLOv11m on BDD100K 10 classes using Kaggle GPU."""
    from ultralytics import YOLO

    model = YOLO("yolo11m.pt")
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=640,
        batch=32,
        device=0,
        workers=4,
        project="/kaggle/working/runs",
        name="yolo11m_bdd100k_ref",
        save_period=5,
    )
    best_weights = "/kaggle/working/runs/yolo11m_bdd100k_ref/weights/best.pt"
    print(f"Training complete! Best weights saved at: {best_weights}")
    return best_weights


if __name__ == "__main__":
    # On Kaggle cell 1, run: !pip install -q ultralytics
    data_yaml = prepare_yolo_dataset_from_bdd100k()
    finetune_yolo11_on_bdd100k(data_yaml, epochs=15)
