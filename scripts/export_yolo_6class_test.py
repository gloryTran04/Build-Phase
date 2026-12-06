"""Export clean 6-class BDD100K images + YOLO .txt labels + data.yaml (zero simulated errors)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.data.bdd100k_parser import parse_bdd100k_json

CLASSES_6 = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES_6)}


def main() -> None:
    data_dir = REPO / "data"
    img_dir = data_dir / "images_subset_2k"
    out_dir = REPO / "exports" / "bdd100k_6class_test_yolo"
    out_img_dir = out_dir / "images" / "test"
    out_lbl_dir = out_dir / "labels" / "test"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    frames = parse_bdd100k_json(data_dir / "annotations_clean.json", images_dir=img_dir)

    n_imgs = 0
    n_boxes = 0
    for fr in frames:
        src_img = img_dir / fr.image_id
        if not src_img.exists():
            continue
        shutil.copy2(src_img, out_img_dir / fr.image_id)
        fw = float(max(fr.width, 1))
        fh = float(max(fr.height, 1))

        yolo_lines: list[str] = []
        for a in fr.annotations:
            if a.category not in CLS_TO_ID:
                continue
            cid = CLS_TO_ID[a.category]
            x1, y1, x2, y2 = a.bbox
            xc = max(0.0, min(1.0, ((x1 + x2) * 0.5) / fw))
            yc = max(0.0, min(1.0, ((y1 + y2) * 0.5) / fh))
            bw = max(0.0, min(1.0, (x2 - x1) / fw))
            bh = max(0.0, min(1.0, (y2 - y1) / fh))
            if bw > 0.0 and bh > 0.0:
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                n_boxes += 1

        stem = Path(fr.image_id).stem
        (out_lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
        n_imgs += 1

    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        f"train: images/test\n"
        f"val: images/test\n"
        f"test: images/test\n\n"
        f"nc: {len(CLASSES_6)}\n"
        f"names: {CLASSES_6}\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Exported clean YOLO 6-class test set: {n_imgs} images, {n_boxes} boxes -> {out_dir}")


if __name__ == "__main__":
    main()
