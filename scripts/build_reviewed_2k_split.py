"""Build a zero-leakage Group-Stratified 1500/200/300 YOLO26m dataset with full attributes from all 2,000 reviewed images."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageStat

CLASSES_6 = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES_6)}
LABEL_COLORS = {
    "car": "#fa3253",
    "traffic sign": "#ff9900",
    "traffic light": "#ffcc00",
    "pedestrian": "#00d26a",
    "truck": "#3399ff",
    "bus": "#aa44ff",
}

REPO = Path(__file__).resolve().parent.parent


@dataclass
class BoxRecord:
    cls_id: int
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    xc: float
    yc: float
    bw: float
    bh: float
    occluded: bool
    truncated: bool
    outside: bool
    z_order: int = 0
    occluded_origin: str = "cvat_xml"      # "cvat_xml" | "geo_backfill"
    truncated_origin: str = "cvat_xml"     # "cvat_xml" | "geo_backfill"


@dataclass
class ImageItem:
    name: str
    member: str
    pool: str  # "rich" (bang/giang/chau) or "natural" (vinh/thai)
    img_path: Path
    width: int
    height: int
    boxes: list[BoxRecord]
    class_counts: Counter
    n_occluded: int
    n_truncated: int
    n_outside: int
    n_small: int
    mean_luma: float
    video_prefix: str
    hard_score: float
    is_hard: bool
    is_dark: bool


def _parse_bool_str(val: str | None) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes"}


def _box_iou(a: BoxRecord, b: BoxRecord) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / max(1e-6, area_a + area_b - inter)


def _box_intersection(a: BoxRecord, b: BoxRecord) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def parse_cvat_member(
    member: str,
    pool: str,
    xml_bytes: bytes,
    img_dir: Path,
) -> list[ImageItem]:
    root = ET.fromstring(xml_bytes)
    items: list[ImageItem] = []

    # Check if this member's source XML had real occluded/truncated flags or came from stripped YOLO .txt
    needs_occluded_backfill = member in {"bang", "giang", "chau"}

    for im_el in root.findall("image"):
        name = Path(im_el.attrib["name"]).name
        img_path = img_dir / name
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image {img_path} for member {member}")

        w = float(im_el.attrib.get("width", 1280))
        h = float(im_el.attrib.get("height", 720))

        with Image.open(img_path) as pil_im:
            mean_luma = float(ImageStat.Stat(pil_im.convert("L")).mean[0])

        boxes: list[BoxRecord] = []
        cls_counts: Counter = Counter()
        n_small = 0

        for b_el in im_el.findall("box"):
            lbl = b_el.attrib["label"]
            if lbl not in CLS_TO_ID:
                continue
            x1 = max(0.0, min(w, float(b_el.attrib["xtl"])))
            y1 = max(0.0, min(h, float(b_el.attrib["ytl"])))
            x2 = max(0.0, min(w, float(b_el.attrib["xbr"])))
            y2 = max(0.0, min(h, float(b_el.attrib["ybr"])))
            bw_px = x2 - x1
            bh_px = y2 - y1
            if bw_px < 1.0 or bh_px < 1.0:
                continue

            xc = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
            yc = max(0.0, min(1.0, ((y1 + y2) * 0.5) / h))
            bw = max(0.0, min(1.0, bw_px / w))
            bh = max(0.0, min(1.0, bh_px / h))

            attr_map = {
                a.attrib.get("name", ""): (a.text or "").strip()
                for a in b_el.findall("attribute")
            }

            occluded = _parse_bool_str(b_el.attrib.get("occluded")) or _parse_bool_str(attr_map.get("occluded"))
            truncated = _parse_bool_str(attr_map.get("truncated"))
            outside = _parse_bool_str(b_el.attrib.get("outside")) or _parse_bool_str(attr_map.get("outside"))
            z_order = int(float(b_el.attrib.get("z_order", 0)))

            trunc_origin = "cvat_xml"
            if not truncated and (x1 <= 2.0 or y1 <= 2.0 or x2 >= w - 2.0 or y2 >= h - 2.0):
                truncated = True
                trunc_origin = "geo_backfill"

            cid = CLS_TO_ID[lbl]
            boxes.append(
                BoxRecord(
                    cls_id=cid,
                    label=lbl,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    xc=xc,
                    yc=yc,
                    bw=bw,
                    bh=bh,
                    occluded=occluded,
                    truncated=truncated,
                    outside=outside,
                    z_order=z_order,
                    occluded_origin="cvat_xml",
                    truncated_origin=trunc_origin,
                )
            )
            cls_counts[lbl] += 1
            if bw_px * bh_px <= 1024.0:
                n_small += 1

        # Perspective occlusion backfill ONLY for members whose source YOLO .txt stripped BDD100K occluded flags
        if needs_occluded_backfill and len(boxes) > 1:
            for i, a in enumerate(boxes):
                if a.occluded:
                    continue
                area_a = max(1.0, (a.x2 - a.x1) * (a.y2 - a.y1))
                for j, b in enumerate(boxes):
                    if i == j:
                        continue
                    if b.y2 >= a.y2 + 3.0 and _box_iou(a, b) < 0.72:
                        cov = _box_intersection(a, b) / area_a
                        if cov >= 0.25:
                            a.occluded = True
                            a.occluded_origin = "geo_backfill"
                            break

        n_occluded = sum(1 for b in boxes if b.occluded)
        n_truncated = sum(1 for b in boxes if b.truncated)
        n_outside = sum(1 for b in boxes if b.outside)
        n_boxes = len(boxes)
        is_dark = mean_luma < 68.0
        hard_score = (
            (2.2 if is_dark else 0.0)
            + (1.8 if n_boxes >= 25 else 0.0)
            + 0.14 * n_occluded
            + 0.10 * n_small
            + 0.05 * n_boxes
            + (0.8 if cls_counts["bus"] > 0 else 0.0)
            + (0.6 if cls_counts["truck"] > 0 else 0.0)
        )
        is_hard = is_dark or n_boxes >= 25 or n_occluded >= 5 or n_small >= 8

        items.append(
            ImageItem(
                name=name,
                member=member,
                pool=pool,
                img_path=img_path,
                width=int(w),
                height=int(h),
                boxes=boxes,
                class_counts=cls_counts,
                n_occluded=n_occluded,
                n_truncated=n_truncated,
                n_outside=n_outside,
                n_small=n_small,
                mean_luma=mean_luma,
                video_prefix=name.split("-")[0],
                hard_score=hard_score,
                is_hard=is_hard,
                is_dark=is_dark,
            )
        )
    return items


def load_all_2000_reviewed() -> list[ImageItem]:
    all_items: list[ImageItem] = []
    for m in ["bang", "giang", "chau"]:
        mdir = REPO / "exports" / "team_train2k_6class" / m
        xml_bytes = (mdir / "annotations_cvat.xml").read_bytes()
        all_items.extend(parse_cvat_member(m, "rich", xml_bytes, mdir / "images"))

    for m, zp in [
        ("vinh", Path(r"D:\Downloads\review_vinh.zip")),
        ("thai", Path(r"D:\Downloads\build_phase_thai.zip")),
    ]:
        with zipfile.ZipFile(zp) as zf:
            xml_bytes = zf.read("annotations.xml")
        img_dir = REPO / "exports" / "team_6class_5members" / m / "images"
        all_items.extend(parse_cvat_member(m, "natural", xml_bytes, img_dir))

    names = [it.name for it in all_items]
    assert len(names) == 2000 and len(set(names)) == 2000, f"Expected 2000 unique images, got {len(names)}/{len(set(names))}"
    return all_items


def group_stratified_split(
    items: list[ImageItem],
    target_val: int = 200,
    target_test: int = 300,
    seed: int = 42,
) -> dict[str, list[ImageItem]]:
    """Split items into train/val/test by video_prefix with balanced rich/natural, bus/truck, and hard cases."""
    rng = random.Random(seed)
    prefix_groups: dict[str, list[ImageItem]] = defaultdict(list)
    for it in items:
        prefix_groups[it.video_prefix].append(it)

    strata_groups: dict[tuple[str, int, int, int], list[list[ImageItem]]] = defaultdict(list)
    for pref, grp in prefix_groups.items():
        pool = "rich" if sum(1 for g in grp if g.pool == "rich") >= len(grp) / 2 else "natural"
        has_rare = 1 if any(g.class_counts["bus"] > 0 or g.class_counts["truck"] > 0 for g in grp) else 0
        has_dark = 1 if any(g.is_dark for g in grp) else 0
        has_dense = 1 if any(len(g.boxes) >= 25 for g in grp) else 0
        strata_groups[(pool, has_rare, has_dark, has_dense)].append(grp)

    for key in strata_groups:
        rng.shuffle(strata_groups[key])

    val_items: list[ImageItem] = []
    test_items: list[ImageItem] = []
    train_items: list[ImageItem] = []

    pool_targets = {
        "rich": {"val": int(round(target_val * 0.60)), "test": int(round(target_test * 0.60))},
        "natural": {"val": target_val - int(round(target_val * 0.60)), "test": target_test - int(round(target_test * 0.60))},
    }

    for pool in ["rich", "natural"]:
        pool_strata = [(k, v) for k, v in strata_groups.items() if k[0] == pool]
        weights = {}
        for k, gs in pool_strata:
            n_k = sum(len(g) for g in gs)
            boost = 1.15 if (k[1] == 1 and (k[2] == 1 or k[3] == 1)) else (1.05 if k[1] == 1 else 0.90)
            weights[k] = n_k * boost
        w_sum = sum(weights.values())

        cur_val = 0
        cur_test = 0
        pool_strata.sort(key=lambda kv: (kv[0][1], kv[0][2], kv[0][3]), reverse=True)

        leftover_groups: list[list[ImageItem]] = []
        for k, gs in pool_strata:
            want_val = int(round(pool_targets[pool]["val"] * (weights[k] / w_sum)))
            want_test = int(round(pool_targets[pool]["test"] * (weights[k] / w_sum)))
            gs_ordered = sorted(gs, key=lambda g: len(g) > 1)

            s_val = 0
            s_test = 0
            for grp in gs_ordered:
                if s_val + len(grp) <= want_val and cur_val + len(grp) <= pool_targets[pool]["val"]:
                    val_items.extend(grp)
                    s_val += len(grp)
                    cur_val += len(grp)
                elif s_test + len(grp) <= want_test and cur_test + len(grp) <= pool_targets[pool]["test"]:
                    test_items.extend(grp)
                    s_test += len(grp)
                    cur_test += len(grp)
                else:
                    leftover_groups.append(grp)

        rng.shuffle(leftover_groups)
        remaining: list[list[ImageItem]] = []
        for grp in leftover_groups:
            if len(grp) == 1 and cur_val < pool_targets[pool]["val"]:
                val_items.extend(grp)
                cur_val += 1
            elif len(grp) == 1 and cur_test < pool_targets[pool]["test"]:
                test_items.extend(grp)
                cur_test += 1
            else:
                remaining.append(grp)

        for grp in remaining:
            train_items.extend(grp)

    splits = {"train": train_items, "val": val_items, "test": test_items}

    seen_imgs: dict[str, str] = {}
    seen_prefs: dict[str, str] = {}
    for sname, sitems in splits.items():
        for it in sitems:
            assert it.name not in seen_imgs, f"Duplicate image {it.name} in {sname} and {seen_imgs[it.name]}"
            seen_imgs[it.name] = sname
            if it.video_prefix in seen_prefs:
                assert seen_prefs[it.video_prefix] == sname, (
                    f"Prefix leakage {it.video_prefix} in {sname} and {seen_prefs[it.video_prefix]}"
                )
            seen_prefs[it.video_prefix] = sname

    return splits


def summarize_split(name: str, items: list[ImageItem]) -> dict:
    cls_c = Counter()
    mem_c = Counter()
    n_bus_imgs = 0
    n_truck_imgs = 0
    n_ped_imgs = 0
    n_dense = 0
    n_dark = 0
    n_hard = 0
    n_small = 0
    occ_preserved = 0
    occ_geo = 0
    trunc_preserved = 0
    trunc_geo = 0
    n_outside = 0

    for it in items:
        cls_c.update(it.class_counts)
        mem_c[it.member] += 1
        if it.class_counts["bus"] > 0:
            n_bus_imgs += 1
        if it.class_counts["truck"] > 0:
            n_truck_imgs += 1
        if it.class_counts["pedestrian"] > 0:
            n_ped_imgs += 1
        if len(it.boxes) >= 25:
            n_dense += 1
        if it.is_dark:
            n_dark += 1
        if it.is_hard:
            n_hard += 1
        n_small += it.n_small
        for b in it.boxes:
            if b.occluded:
                if b.occluded_origin == "cvat_xml":
                    occ_preserved += 1
                else:
                    occ_geo += 1
            if b.truncated:
                if b.truncated_origin == "cvat_xml":
                    trunc_preserved += 1
                else:
                    trunc_geo += 1
            if b.outside:
                n_outside += 1

    return {
        "split": name,
        "images": len(items),
        "unique_prefixes": len({it.video_prefix for it in items}),
        "total_boxes": int(sum(cls_c.values())),
        "classes": {c: int(cls_c[c]) for c in CLASSES_6},
        "members": dict(mem_c),
        "images_with_bus": n_bus_imgs,
        "images_with_truck": n_truck_imgs,
        "images_with_pedestrian": n_ped_imgs,
        "dense_ge25_images": n_dense,
        "dark_night_images": n_dark,
        "hard_case_images": n_hard,
        "small_le32px_boxes": n_small,
        "occluded_boxes_total": occ_preserved + occ_geo,
        "occluded_preserved_cvat": occ_preserved,
        "occluded_geo_backfill": occ_geo,
        "truncated_boxes_total": trunc_preserved + trunc_geo,
        "truncated_preserved_cvat": trunc_preserved,
        "truncated_geo_backfill": trunc_geo,
        "outside_boxes_total": n_outside,
    }


def build_cvat_xml_bytes(split_name: str, items: list[ImageItem]) -> bytes:
    """Serialize split items into full CVAT for Images 1.1 XML with occluded, truncated, and outside."""
    root = ET.Element("annotations")
    ver = ET.SubElement(root, "version")
    ver.text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    t_name = ET.SubElement(task, "name")
    t_name.text = f"BDD100K_6Class_{split_name.upper()}"
    t_size = ET.SubElement(task, "size")
    t_size.text = str(len(items))
    t_mode = ET.SubElement(task, "mode")
    t_mode.text = "annotation"
    labels_el = ET.SubElement(task, "labels")
    for cls_name in CLASSES_6:
        lbl_el = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl_el, "name").text = cls_name
        ET.SubElement(lbl_el, "color").text = LABEL_COLORS.get(cls_name, "#ffffff")
        ET.SubElement(lbl_el, "type").text = "rectangle"
        attrs_el = ET.SubElement(lbl_el, "attributes")
        for attr_name in ["occluded", "truncated", "outside"]:
            a_el = ET.SubElement(attrs_el, "attribute")
            ET.SubElement(a_el, "name").text = attr_name
            ET.SubElement(a_el, "mutable").text = "False"
            ET.SubElement(a_el, "input_type").text = "checkbox"
            ET.SubElement(a_el, "default_value").text = "false"
            ET.SubElement(a_el, "values").text = "false\ntrue"

    for idx, it in enumerate(sorted(items, key=lambda x: x.name)):
        im_el = ET.SubElement(
            root,
            "image",
            {
                "id": str(idx),
                "name": it.name,
                "width": str(it.width),
                "height": str(it.height),
            },
        )
        for b in it.boxes:
            b_el = ET.SubElement(
                im_el,
                "box",
                {
                    "label": b.label,
                    "source": "manual" if b.occluded_origin == "cvat_xml" else "backfill",
                    "occluded": "1" if b.occluded else "0",
                    "outside": "1" if b.outside else "0",
                    "xtl": f"{b.x1:.2f}",
                    "ytl": f"{b.y1:.2f}",
                    "xbr": f"{b.x2:.2f}",
                    "ybr": f"{b.y2:.2f}",
                    "z_order": str(b.z_order),
                },
            )
            a_occ = ET.SubElement(b_el, "attribute", {"name": "occluded"})
            a_occ.text = "true" if b.occluded else "false"
            a_tr = ET.SubElement(b_el, "attribute", {"name": "truncated"})
            a_tr.text = "true" if b.truncated else "false"
            a_out = ET.SubElement(b_el, "attribute", {"name": "outside"})
            a_out.text = "true" if b.outside else "false"

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def build_bdd100k_json_bytes(items: list[ImageItem]) -> bytes:
    """Serialize split items into BDD100K JSON compatible with src.data.bdd100k_parser.parse_bdd100k_json."""
    payload = []
    for idx, it in enumerate(sorted(items, key=lambda x: x.name)):
        labels_list = []
        for b_idx, b in enumerate(it.boxes, start=1):
            labels_list.append(
                {
                    "id": b_idx,
                    "category": b.label,
                    "attributes": {
                        "occluded": b.occluded,
                        "truncated": b.truncated,
                        "outside": b.outside,
                    },
                    "box2d": {
                        "x1": round(b.x1, 2),
                        "y1": round(b.y1, 2),
                        "x2": round(b.x2, 2),
                        "y2": round(b.y2, 2),
                    },
                }
            )
        payload.append(
            {
                "name": it.name,
                "cvat_frame": idx,
                "width": it.width,
                "height": it.height,
                "attributes": {
                    "weather": "undefined",
                    "scene": "city street",
                    "timeofday": "night" if it.is_dark else "daytime",
                    "reviewer": it.member,
                },
                "labels": labels_list,
            }
        )
    return json.dumps(payload, indent=2).encode("utf-8")


def export_yolo_zip(
    splits: dict[str, list[ImageItem]],
    manifest_payload: dict,
    out_zip: Path,
) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sname, sitems in splits.items():
            sorted_items = sorted(sitems, key=lambda x: x.name)
            for it in sorted_items:
                zf.write(it.img_path, f"images/{sname}/{it.name}")
                lines = [
                    f"{b.cls_id} {b.xc:.6f} {b.yc:.6f} {b.bw:.6f} {b.bh:.6f}"
                    for b in it.boxes
                ]
                zf.writestr(
                    f"labels/{sname}/{Path(it.name).stem}.txt",
                    "\n".join(lines) + ("\n" if lines else ""),
                )
            zf.writestr(
                f"annotations/{sname}_cvat.xml",
                build_cvat_xml_bytes(sname, sorted_items),
            )
            zf.writestr(
                f"annotations/{sname}_bdd100k.json",
                build_bdd100k_json_bytes(sorted_items),
            )

        yaml_text = (
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n\n"
            "nc: 6\n"
            f"names: {CLASSES_6}\n"
        )
        zf.writestr("data.yaml", yaml_text)
        zf.writestr("split_manifest.json", json.dumps(manifest_payload, indent=2))


def main() -> None:
    items = load_all_2000_reviewed()
    splits = group_stratified_split(items, target_val=200, target_test=300, seed=42)

    summaries = {s: summarize_split(s, splits[s]) for s in ["train", "val", "test"]}
    for s, info in summaries.items():
        print(
            f"[{s.upper():5s}] imgs={info['images']} prefixes={info['unique_prefixes']} "
            f"boxes={info['total_boxes']} | bus={info['classes']['bus']} ({info['images_with_bus']} imgs) "
            f"truck={info['classes']['truck']} ({info['images_with_truck']} imgs) "
            f"ped={info['classes']['pedestrian']} | hard={info['hard_case_images']} "
            f"dark={info['dark_night_images']} dense={info['dense_ge25_images']}"
        )
        print(
            f"        occluded={info['occluded_boxes_total']} "
            f"(cvat={info['occluded_preserved_cvat']}, geo={info['occluded_geo_backfill']}) | "
            f"truncated={info['truncated_boxes_total']} "
            f"(cvat={info['truncated_preserved_cvat']}, geo={info['truncated_geo_backfill']}) | "
            f"outside={info['outside_boxes_total']}"
        )
        print(f"        classes={info['classes']} | members={info['members']}")

    md5_by_split: dict[str, set[str]] = {}
    for s, sitems in splits.items():
        md5_by_split[s] = {hashlib.md5(it.img_path.read_bytes()).hexdigest() for it in sitems}
    overlap_report = {
        "md5_train_val": len(md5_by_split["train"] & md5_by_split["val"]),
        "md5_train_test": len(md5_by_split["train"] & md5_by_split["test"]),
        "md5_val_test": len(md5_by_split["val"] & md5_by_split["test"]),
    }
    print("MD5 overlaps:", overlap_report)

    manifest_payload = {
        "summaries": summaries,
        "overlaps": overlap_report,
        "splits": {
            s: [it.name for it in sorted(splits[s], key=lambda x: x.name)]
            for s in ["train", "val", "test"]
        },
    }

    out_zip = Path(r"D:\Downloads\bdd100k_6class_yolo26m_complete.zip")
    export_yolo_zip(splits, manifest_payload, out_zip)
    print(f"Exported complete YOLO26m dataset zip: {out_zip} ({out_zip.stat().st_size / 1e6:.2f} MB)")

    manifest_path = REPO / "exports" / "reviewed_2k_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
