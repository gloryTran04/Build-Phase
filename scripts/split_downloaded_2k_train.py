"""Split D:\\Downloads\\bdd100k_6class_2000train_500val.zip (2,000 train imgs) evenly into 5x400 packs
for bang, vinh, chau, thai, giang with images/, YOLO labels/, CVAT 1.1 XML, and .zip archives.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.cvat_bridge.client import export_frames_to_cvat_xml
from src.schemas import BBoxAnnotation, FrameRecord

CLASSES_6 = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]
MEMBERS = ["bang", "vinh", "chau", "thai", "giang"]


def _strip_scene_tags_in_xml(xml_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for img_el in root.findall(".//image"):
        for tag_el in list(img_el.findall("tag")):
            img_el.remove(tag_el)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    zip_src = Path(r"D:\Downloads\bdd100k_6class_2000train_500val.zip")
    out_root = REPO / "exports" / "team_train2k_6class"
    if out_root.exists():
        import shutil
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []
    with zipfile.ZipFile(zip_src) as zf:
        tr_imgs = sorted(f for f in zf.namelist() if f.startswith("images/train/") and f.endswith(".jpg"))
        assert len(tr_imgs) == 2000, f"Expected 2000 train images, got {len(tr_imgs)}"

        # Interleave 5-way so class richness is balanced across all 5 members (400 imgs each)
        buckets: list[list[str]] = [[] for _ in MEMBERS]
        for idx, img_entry in enumerate(tr_imgs):
            buckets[idx % len(MEMBERS)].append(img_entry)

        ann_id_counter = 1
        for m_idx, m_name in enumerate(MEMBERS):
            m_dir = out_root / m_name
            m_img_dir = m_dir / "images"
            m_lbl_dir = m_dir / "labels"
            m_img_dir.mkdir(parents=True, exist_ok=True)
            m_lbl_dir.mkdir(parents=True, exist_ok=True)

            m_frames: list[FrameRecord] = []
            cls_counts: Counter = Counter()

            for local_idx, img_entry in enumerate(buckets[m_idx]):
                img_name = Path(img_entry).name
                stem = Path(img_name).stem
                lbl_entry = f"labels/train/{stem}.txt"

                img_bytes = zf.read(img_entry)
                dst_img = m_img_dir / img_name
                dst_img.write_bytes(img_bytes)

                with Image.open(dst_img) as im:
                    w, h = im.size

                lbl_text = zf.read(lbl_entry).decode("utf-8") if lbl_entry in zf.namelist() else ""
                (m_lbl_dir / f"{stem}.txt").write_text(lbl_text, encoding="utf-8")

                anns: list[BBoxAnnotation] = []
                for line in lbl_text.splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    cat = CLASSES_6[cid]
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1 = (xc - 0.5 * bw) * w
                    y1 = (yc - 0.5 * bh) * h
                    x2 = (xc + 0.5 * bw) * w
                    y2 = (yc + 0.5 * bh) * h
                    anns.append(
                        BBoxAnnotation(
                            ann_id=ann_id_counter,
                            category=cat,
                            bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        )
                    )
                    ann_id_counter += 1
                    cls_counts[cat] += 1

                m_frames.append(
                    FrameRecord(
                        image_id=img_name,
                        cvat_frame=local_idx,
                        width=w,
                        height=h,
                        image_path=str(dst_img),
                        annotations=anns,
                    )
                )

            xml_path = m_dir / "annotations_cvat.xml"
            export_frames_to_cvat_xml(m_frames, xml_path)
            _strip_scene_tags_in_xml(xml_path)

            (m_dir / "data.yaml").write_text(
                f"path: {m_dir.as_posix()}\ntrain: images\nval: images\n\nnc: 6\nnames: {CLASSES_6}\n",
                encoding="utf-8",
            )
            (m_dir / "HUONG_DAN.md").write_text(
                f"# Gói 400 ảnh Train 6-Class `{m_name}`\n\n"
                f"- Gồm `400` ảnh `.jpg` trong `images/`, `400` file nhãn YOLO `.txt` trong `labels/`, và `annotations_cvat.xml`.\n"
                f"- Để đưa lên CVAT soát/sửa: tạo Task 6 class (`car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus`), kéo `images/` vào rồi Upload annotations -> CVAT 1.1 -> `annotations_cvat.xml`.\n",
                encoding="utf-8",
            )

            zip_out = out_root / f"{m_name}_train6class_400imgs.zip"
            with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for p in sorted(m_dir.rglob("*")):
                    if p.is_file():
                        zout.write(p, arcname=str(p.relative_to(m_dir)))

            summary.append(
                {
                    "member": m_name,
                    "images": len(m_frames),
                    "boxes": sum(cls_counts.values()),
                    "class_counts": dict(cls_counts),
                    "zip_mb": round(zip_out.stat().st_size / (1024 * 1024), 2),
                }
            )

    (out_root / "MANIFEST.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
