"""Build an isolated 6-class BDD100K evaluation dataset with exact 30% realistic error injection.

Guarantees 0 image overlap and 0 video-prefix overlap against the team's reviewed 2k dataset
(`exports/reviewed_2k_split_manifest.json`), enforces strict 6-class labels, neutral
annotation telemetry, and exports both unified and cleanly separated clean/error artifacts.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES_6: list[str] = [
    "car",
    "traffic sign",
    "traffic light",
    "pedestrian",
    "truck",
    "bus",
]
CLS_TO_ID: dict[str, int] = {c: i for i, c in enumerate(CLASSES_6)}
RAW_ALIASES: dict[str, str] = {"person": "pedestrian"}
CONFUSION_SWAPS_6: dict[str, str] = {
    "car": "truck",
    "truck": "bus",
    "bus": "truck",
    "traffic light": "traffic sign",
    "traffic sign": "traffic light",
}
SAFETY_CLASSES_6: set[str] = {"pedestrian", "traffic light", "traffic sign"}
GHOST_CLASSES_6: list[str] = ["car", "traffic sign", "traffic light"]


def _norm_cat(raw_cat: str | None) -> str:
    c = str(raw_cat or "").strip()
    return RAW_ALIASES.get(c, c)


def load_exclusion_sets(manifest_path: Path) -> tuple[set[str], set[str]]:
    """Load all Reviewed 2k image IDs and their dashcam video prefixes."""
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    exclude_ids: set[str] = set()
    for sp in ("train", "val", "test"):
        exclude_ids.update(str(x) for x in mf["splits"][sp])
    exclude_vids = {name.split("-")[0] for name in exclude_ids}
    return exclude_ids, exclude_vids


def _box_ioa(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    return inter / area_a


def _filter_bdd_labels(raw_labels: list[dict]) -> list[dict]:
    """Normalize labels to strict 6 classes with numeric box2d and clean integer ids."""
    out: list[dict] = []
    for lbl in raw_labels or []:
        cat = _norm_cat(lbl.get("category"))
        b2 = lbl.get("box2d")
        if cat not in CLS_TO_ID or not b2:
            continue
        x1, y1, x2, y2 = float(b2["x1"]), float(b2["y1"]), float(b2["x2"]), float(b2["y2"])
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            continue
        attrs = lbl.get("attributes") or {}
        out.append(
            {
                "id": len(out) + 1,
                "category": cat,
                "attributes": {
                    "occluded": bool(attrs.get("occluded", False)),
                    "truncated": bool(attrs.get("truncated", False)),
                    "trafficLightColor": attrs.get("trafficLightColor", "none"),
                },
                "box2d": {"x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2)},
            }
        )
    return out


def load_local_disjoint_pool(
    clean_json_path: Path,
    subset_images_dir: Path,
    supplement_zip_path: Path,
    exclude_ids: set[str],
    exclude_vids: set[str],
    target_count: int,
    seed: int = 42,
) -> list[dict]:
    """Collect disjoint 6-class frames from local annotations_clean.json and supplement zip."""
    candidates: list[dict] = []
    seen_names: set[str] = set()

    # Source 1 (priority, rich metadata)
    clean_recs = json.loads(clean_json_path.read_text(encoding="utf-8"))
    for rec in clean_recs:
        name = str(rec.get("name", ""))
        vid = name.split("-")[0]
        if not name or name in exclude_ids or vid in exclude_vids or name in seen_names:
            continue
        img_path = subset_images_dir / name
        if not img_path.exists():
            continue
        labels = _filter_bdd_labels(rec.get("labels", []))
        if len(labels) < 2:
            continue
        attrs = dict(rec.get("attributes") or {})
        attrs.setdefault("weather", "clear")
        attrs.setdefault("scene", "city street")
        attrs.setdefault("timeofday", "daytime")
        candidates.append(
            {
                "name": name,
                "attributes": attrs,
                "labels": labels,
                "has_real_attrs": True,
                "width": 1280,
                "height": 720,
                "src_type": "disk",
                "src_path": str(img_path),
            }
        )
        seen_names.add(name)

    # Source 2 (supplement from local BDD100K 6-class zip if needed)
    if len(candidates) < target_count and supplement_zip_path.exists():
        with zipfile.ZipFile(supplement_zip_path, "r") as zf:
            img_entries: dict[str, str] = {}
            lbl_entries: dict[str, str] = {}
            for member in zf.namelist():
                lower = member.lower()
                if lower.endswith(".jpg"):
                    img_entries[Path(member).name] = member
                elif lower.endswith(".txt"):
                    lbl_entries[Path(member).stem] = member

            for name in sorted(img_entries.keys()):
                vid = name.split("-")[0]
                if name in exclude_ids or vid in exclude_vids or name in seen_names:
                    continue
                stem = Path(name).stem
                lbl_member = lbl_entries.get(stem)
                if not lbl_member:
                    continue
                img_bytes = zf.read(img_entries[name])
                with Image.open(io.BytesIO(img_bytes)) as im:
                    w, h = im.size
                txt = zf.read(lbl_member).decode("utf-8", errors="ignore").strip()
                labels: list[dict] = []
                for line in txt.splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    if cid < 0 or cid >= len(CLASSES_6):
                        continue
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1 = max(0.0, (xc - bw * 0.5) * w)
                    y1 = max(0.0, (yc - bh * 0.5) * h)
                    x2 = min(float(w), (xc + bw * 0.5) * w)
                    y2 = min(float(h), (yc + bh * 0.5) * h)
                    if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
                        continue
                    labels.append(
                        {
                            "id": len(labels) + 1,
                            "category": CLASSES_6[cid],
                            "attributes": {
                                "occluded": False,
                                "truncated": False,
                                "trafficLightColor": "none",
                            },
                            "box2d": {
                                "x1": round(x1, 2),
                                "y1": round(y1, 2),
                                "x2": round(x2, 2),
                                "y2": round(y2, 2),
                            },
                        }
                    )
                if len(labels) < 2:
                    continue
                candidates.append(
                    {
                        "name": name,
                        "attributes": {
                            "weather": "clear",
                            "scene": "city street",
                            "timeofday": "daytime",
                        },
                        "labels": labels,
                        "has_real_attrs": False,
                        "width": int(w),
                        "height": int(h),
                        "src_type": "zip",
                        "src_zip": str(supplement_zip_path),
                        "zip_member": img_entries[name],
                    }
                )
                seen_names.add(name)

    if len(candidates) < target_count:
        raise RuntimeError(
            f"Only found {len(candidates)} eligible disjoint 6-class frames locally (needed {target_count})."
        )

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:target_count]
    for idx, rec in enumerate(selected):
        rec["cvat_frame"] = idx
    return selected


def load_kaggle_disjoint_pool(
    val_labels_json: Path,
    val_images_dir: Path,
    exclude_ids: set[str],
    exclude_vids: set[str],
    target_count: int,
    seed: int = 42,
) -> list[dict]:
    """Collect stratified disjoint 6-class frames strictly from BDD100K val split."""
    recs = json.loads(val_labels_json.read_text(encoding="utf-8"))
    buckets: dict[tuple[str, str], list[dict]] = {}
    for rec in recs:
        name = str(rec.get("name", ""))
        vid = name.split("-")[0]
        if not name or name in exclude_ids or vid in exclude_vids:
            continue
        img_path = val_images_dir / name
        if not img_path.exists():
            continue
        labels = _filter_bdd_labels(rec.get("labels", []))
        if len(labels) < 2:
            continue
        attrs = dict(rec.get("attributes") or {})
        tod = str(attrs.get("timeofday", "unknown"))
        wth = "adverse" if attrs.get("weather") in {"rainy", "foggy", "snowy"} else "normal"
        buckets.setdefault((tod, wth), []).append(
            {
                "name": name,
                "attributes": attrs,
                "labels": labels,
                "has_real_attrs": True,
                "width": 1280,
                "height": 720,
                "src_type": "disk",
                "src_path": str(img_path),
            }
        )

    rng = random.Random(seed)
    selected: list[dict] = []
    per_bucket = max(1, target_count // max(1, len(buckets)))
    leftovers: list[dict] = []
    for grp in buckets.values():
        rng.shuffle(grp)
        selected.extend(grp[:per_bucket])
        leftovers.extend(grp[per_bucket:])
    rng.shuffle(leftovers)
    selected.extend(leftovers[: max(0, target_count - len(selected))])
    selected = selected[:target_count]
    if len(selected) < target_count:
        raise RuntimeError(
            f"Only found {len(selected)} eligible disjoint 6-class frames on Kaggle val (needed {target_count})."
        )
    rng.shuffle(selected)
    for idx, rec in enumerate(selected):
        rec["cvat_frame"] = idx
    return selected


def inject_strict_6class_errors(
    clean_records: list[dict],
    error_rate: float = 0.30,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Inject realistic defects into an exact error_rate fraction with neutral timing telemetry."""
    rng = np.random.default_rng(seed)
    n_total = len(clean_records)
    n_err = int(round(n_total * error_rate))

    # Complexity weights for choosing which frames receive errors
    comp_weights = np.empty(n_total, dtype=np.float64)
    for i, rec in enumerate(clean_records):
        attrs = rec.get("attributes") or {}
        night_pen = 1.30 if attrs.get("timeofday") == "night" else 1.0
        rain_pen = 1.20 if attrs.get("weather") in {"rainy", "foggy", "snowy"} else 1.0
        crowd_pen = 1.0 + 0.025 * len(rec["labels"])
        comp_weights[i] = night_pen * rain_pen * crowd_pen
    comp_probs = comp_weights / comp_weights.sum()

    err_indices = set(int(i) for i in rng.choice(n_total, size=n_err, replace=False, p=comp_probs))

    noisy_records: list[dict] = []
    gt_records: list[dict] = []

    for idx, rec in enumerate(clean_records):
        rec_copy = {
            "name": rec["name"],
            "cvat_frame": int(rec["cvat_frame"]),
            "attributes": dict(rec["attributes"]),
            "labels": copy.deepcopy(rec["labels"]),
        }
        w = float(rec.get("width", 1280))
        h = float(rec.get("height", 720))
        has_real_attrs = bool(rec.get("has_real_attrs", True))
        labels = rec_copy["labels"]

        # Neutral timing telemetry across BOTH clean and error frames (0 synthetic rush bias)
        expected_sec = 8.0 + 3.8 * len(labels) * (1.2 if rec_copy["attributes"].get("timeofday") == "night" else 1.0)
        rec_copy["attributes"]["annotation_time_sec"] = round(
            float(max(4.0, rng.normal(expected_sec, expected_sec * 0.16))), 2
        )

        if idx not in err_indices:
            noisy_records.append(rec_copy)
            gt_records.append(
                {
                    "image_id": rec_copy["name"],
                    "has_error": False,
                    "has_safety_critical_error": False,
                    "injected_errors": [],
                }
            )
            continue

        n_defects = int(rng.choice([1, 2, 3], p=[0.50, 0.35, 0.15]))
        used_ids: set[int] = set()
        injected: list[dict] = []
        next_ann_id = max((lbl["id"] for lbl in labels), default=0) + 1000

        def _try_missing() -> bool:
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            if len(labels) < 2 or not avail:
                return False
            wts = []
            for lab in avail:
                b = lab["box2d"]
                area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
                small_w = 2.6 if area < 42 * 42 else (1.5 if area < 75 * 75 else 0.7)
                occ_w = 1.6 if lab["attributes"].get("occluded") else 1.0
                vru_w = 1.3 if lab["category"] in SAFETY_CLASSES_6 else 1.0
                wts.append(small_w * occ_w * vru_w)
            p_w = np.array(wts, dtype=np.float64)
            p_w /= p_w.sum()
            victim = avail[int(rng.choice(len(avail), p=p_w))]
            used_ids.add(victim["id"])
            labels[:] = [lab for lab in labels if lab["id"] != victim["id"]]
            b = victim["box2d"]
            injected.append(
                {
                    "type": "MISSING_OBJECT",
                    "category": victim["category"],
                    "bbox": [b["x1"], b["y1"], b["x2"], b["y2"]],
                    "safety_critical": victim["category"] in SAFETY_CLASSES_6,
                }
            )
            return True

        def _try_swap() -> bool:
            avail = [lab for lab in labels if lab["id"] not in used_ids and lab["category"] in CONFUSION_SWAPS_6]
            if not avail:
                return False
            victim = avail[int(rng.integers(0, len(avail)))]
            old_cat = victim["category"]
            new_cat = CONFUSION_SWAPS_6[old_cat]
            victim["category"] = new_cat
            used_ids.add(victim["id"])
            b = victim["box2d"]
            injected.append(
                {
                    "type": "CLASS_CONFUSION",
                    "ann_id": victim["id"],
                    "from_category": old_cat,
                    "to_category": new_cat,
                    "bbox": [b["x1"], b["y1"], b["x2"], b["y2"]],
                    "safety_critical": old_cat in SAFETY_CLASSES_6 or new_cat in SAFETY_CLASSES_6,
                }
            )
            return True

        def _try_boundary() -> bool:
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            if not avail:
                return False
            victim = avail[int(rng.integers(0, len(avail)))]
            b = victim["box2d"]
            bw = b["x2"] - b["x1"]
            bh = b["y2"] - b["y1"]
            if bw < 10.0 or bh < 10.0:
                return False
            if rng.random() < 0.55:
                nx1 = max(0.0, b["x1"] - bw * rng.uniform(0.18, 0.32))
                ny1 = max(0.0, b["y1"] - bh * rng.uniform(0.18, 0.30))
                nx2 = min(w, b["x2"] + bw * rng.uniform(0.18, 0.32))
                ny2 = min(h, b["y2"] + bh * rng.uniform(0.18, 0.30))
            else:
                nx1 = b["x1"] + bw * rng.uniform(0.18, 0.28)
                ny1 = b["y1"] + bh * rng.uniform(0.18, 0.26)
                nx2 = b["x2"] - bw * rng.uniform(0.18, 0.28)
                ny2 = b["y2"] - bh * rng.uniform(0.18, 0.26)
            if nx2 <= nx1 + 4.0 or ny2 <= ny1 + 4.0:
                return False
            victim["box2d"] = {
                "x1": round(float(nx1), 2),
                "y1": round(float(ny1), 2),
                "x2": round(float(nx2), 2),
                "y2": round(float(ny2), 2),
            }
            used_ids.add(victim["id"])
            injected.append(
                {
                    "type": "BOUNDARY_MISMATCH",
                    "ann_id": victim["id"],
                    "category": victim["category"],
                    "bbox": [
                        victim["box2d"]["x1"],
                        victim["box2d"]["y1"],
                        victim["box2d"]["x2"],
                        victim["box2d"]["y2"],
                    ],
                    "safety_critical": victim["category"] in SAFETY_CLASSES_6,
                }
            )
            return True

        def _try_occlusion() -> bool:
            if not has_real_attrs or len(labels) < 2:
                return False
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            if not avail:
                return False
            cands = []
            for lab in avail:
                lb = [lab["box2d"]["x1"], lab["box2d"]["y1"], lab["box2d"]["x2"], lab["box2d"]["y2"]]
                max_ioa = max(
                    _box_ioa(lb, [o["box2d"]["x1"], o["box2d"]["y1"], o["box2d"]["x2"], o["box2d"]["y2"]])
                    for o in labels
                    if o["id"] != lab["id"]
                )
                if (lab["attributes"]["occluded"] and max_ioa >= 0.25) or (
                    not lab["attributes"]["occluded"] and max_ioa < 0.02
                ):
                    cands.append(lab)
            if not cands:
                return False
            victim = cands[int(rng.integers(0, len(cands)))]
            victim["attributes"]["occluded"] = not victim["attributes"]["occluded"]
            used_ids.add(victim["id"])
            b = victim["box2d"]
            injected.append(
                {
                    "type": "OCCLUSION_CONFLICT",
                    "ann_id": victim["id"],
                    "category": victim["category"],
                    "bbox": [b["x1"], b["y1"], b["x2"], b["y2"]],
                    "safety_critical": victim["category"] in SAFETY_CLASSES_6,
                }
            )
            return True

        def _try_dup_or_ghost() -> bool:
            nonlocal next_ann_id
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            if avail and rng.random() < 0.65:
                src = avail[int(rng.integers(0, len(avail)))]
                sb = src["box2d"]
                dx1 = float(rng.uniform(-6.0, 6.0))
                dy1 = float(rng.uniform(-6.0, 6.0))
                dx2 = float(rng.uniform(-6.0, 6.0))
                dy2 = float(rng.uniform(-6.0, 6.0))
                nx1 = max(0.0, min(w - 6.0, sb["x1"] + dx1))
                ny1 = max(0.0, min(h - 6.0, sb["y1"] + dy1))
                nx2 = max(nx1 + 5.0, min(w, sb["x2"] + dx2))
                ny2 = max(ny1 + 5.0, min(h, sb["y2"] + dy2))
                new_id = next_ann_id
                next_ann_id += 1
                labels.append(
                    {
                        "id": new_id,
                        "category": src["category"],
                        "attributes": copy.deepcopy(src["attributes"]),
                        "box2d": {"x1": round(nx1, 2), "y1": round(ny1, 2), "x2": round(nx2, 2), "y2": round(ny2, 2)},
                    }
                )
                used_ids.add(new_id)
                injected.append(
                    {
                        "type": "DUPLICATE_BOX",
                        "ann_id": new_id,
                        "category": src["category"],
                        "bbox": [round(nx1, 2), round(ny1, 2), round(nx2, 2), round(ny2, 2)],
                        "safety_critical": False,
                    }
                )
                return True
            # Ghost box in sky / margin strictly from GHOST_CLASSES_6
            gcat = GHOST_CLASSES_6[int(rng.integers(0, len(GHOST_CLASSES_6)))]
            gw = float(rng.uniform(22.0, 48.0))
            gh = float(rng.uniform(18.0, 40.0))
            gx1 = float(rng.uniform(40.0, max(60.0, w - gw - 40.0)))
            gy1 = float(rng.uniform(30.0, max(50.0, h * 0.42)))
            new_id = next_ann_id
            next_ann_id += 1
            labels.append(
                {
                    "id": new_id,
                    "category": gcat,
                    "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "none"},
                    "box2d": {
                        "x1": round(gx1, 2),
                        "y1": round(gy1, 2),
                        "x2": round(gx1 + gw, 2),
                        "y2": round(gy1 + gh, 2),
                    },
                }
            )
            used_ids.add(new_id)
            injected.append(
                {
                    "type": "GHOST_BOX",
                    "ann_id": new_id,
                    "category": gcat,
                    "bbox": [round(gx1, 2), round(gy1, 2), round(gx1 + gw, 2), round(gy1 + gh, 2)],
                    "safety_critical": gcat in SAFETY_CLASSES_6,
                }
            )
            return True

        defect_handlers = {
            "MISSING_OBJECT": _try_missing,
            "CLASS_CONFUSION": _try_swap,
            "BOUNDARY_MISMATCH": _try_boundary,
            "OCCLUSION_CONFLICT": _try_occlusion,
            "DUPLICATE_OR_GHOST": _try_dup_or_ghost,
        }
        defect_names = [
            "MISSING_OBJECT",
            "CLASS_CONFUSION",
            "BOUNDARY_MISMATCH",
            "OCCLUSION_CONFLICT",
            "DUPLICATE_OR_GHOST",
        ]
        defect_probs = [0.40, 0.24, 0.18, 0.10, 0.08]

        for _ in range(n_defects):
            choice = str(rng.choice(defect_names, p=defect_probs))
            if not defect_handlers[choice]():
                # Fallback order guaranteed to succeed when boxes remain
                for fb in ("BOUNDARY_MISMATCH", "MISSING_OBJECT", "CLASS_CONFUSION", "DUPLICATE_OR_GHOST"):
                    if defect_handlers[fb]():
                        break

        if not injected:
            # Hard fallback guarantee so exact n_err error frames always have >= 1 defect
            for fb in ("BOUNDARY_MISMATCH", "MISSING_OBJECT", "DUPLICATE_OR_GHOST"):
                if defect_handlers[fb]():
                    break

        noisy_records.append(rec_copy)
        gt_records.append(
            {
                "image_id": rec_copy["name"],
                "has_error": True,
                "has_safety_critical_error": any(bool(e.get("safety_critical")) for e in injected),
                "injected_errors": injected,
            }
        )

    return noisy_records, gt_records


def _strip_clean_export_records(clean_records: list[dict]) -> list[dict]:
    """Produce clean BDD100K schema records without internal loader fields."""
    out: list[dict] = []
    for rec in clean_records:
        out.append(
            {
                "name": rec["name"],
                "cvat_frame": int(rec["cvat_frame"]),
                "attributes": dict(rec["attributes"]),
                "labels": copy.deepcopy(rec["labels"]),
            }
        )
    return out


def export_isolated_dataset(
    selected_records: list[dict],
    error_rate: float,
    seed: int,
    exclude_ids: set[str],
    exclude_vids: set[str],
    out_dir: Path,
    zip_out: Path | None = None,
) -> dict:
    """Materialize images, clean/noisy JSONs, separated subsets, YOLO labels, audit & optional zip."""
    if out_dir.exists():
        shutil.rmtree(out_dir)

    all_eval_dir = out_dir / "all_eval"
    all_imgs_dir = all_eval_dir / "images"
    yolo_lbl_dir = out_dir / "yolo_noisy_6cls" / "labels"
    all_imgs_dir.mkdir(parents=True, exist_ok=True)
    yolo_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Copy / extract unique images once into all_eval/images/
    dim_map: dict[str, tuple[float, float]] = {}
    zip_handles: dict[str, zipfile.ZipFile] = {}
    try:
        for rec in selected_records:
            name = rec["name"]
            dst = all_imgs_dir / name
            if rec["src_type"] == "disk":
                shutil.copy2(rec["src_path"], dst)
            else:
                zpath = rec["src_zip"]
                if zpath not in zip_handles:
                    zip_handles[zpath] = zipfile.ZipFile(zpath, "r")
                dst.write_bytes(zip_handles[zpath].read(rec["zip_member"]))
            dim_map[name] = (float(rec.get("width", 1280)), float(rec.get("height", 720)))
    finally:
        for zf in zip_handles.values():
            zf.close()

    clean_export = _strip_clean_export_records(selected_records)
    noisy_records, gt_records = inject_strict_6class_errors(selected_records, error_rate=error_rate, seed=seed)

    # Save unified all_eval artifacts
    (all_eval_dir / "annotations_clean_6cls.json").write_text(
        json.dumps(clean_export, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (all_eval_dir / "annotations_noisy_6cls_30err.json").write_text(
        json.dumps(noisy_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (all_eval_dir / "ground_truth_errors.json").write_text(
        json.dumps(gt_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Save YOLO 5-column labels for the noisy annotations (images live in ../all_eval/images)
    for rec in noisy_records:
        name = rec["name"]
        w, h = dim_map[name]
        lines = []
        for lbl in rec["labels"]:
            cid = CLS_TO_ID[lbl["category"]]
            b = lbl["box2d"]
            xc = max(0.0, min(1.0, ((b["x1"] + b["x2"]) * 0.5) / w))
            yc = max(0.0, min(1.0, ((b["y1"] + b["y2"]) * 0.5) / h))
            bw = max(0.0, min(1.0, (b["x2"] - b["x1"]) / w))
            bh = max(0.0, min(1.0, (b["y2"] - b["y1"]) / h))
            if bw > 0.0 and bh > 0.0:
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (yolo_lbl_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    (out_dir / "yolo_noisy_6cls" / "data.yaml").write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: all_eval/images\n"
        "val: all_eval/images\n"
        "images: all_eval/images\n"
        "labels: yolo_noisy_6cls/labels\n\n"
        f"nc: {len(CLASSES_6)}\n"
        f"names: {CLASSES_6}\n",
        encoding="utf-8",
    )

    # Save cleanly separated clean & error directories
    clean_only_recs = [r for r, g in zip(noisy_records, gt_records) if not g["has_error"]]
    error_only_recs = [r for r, g in zip(noisy_records, gt_records) if g["has_error"]]
    gt_error_only = [g for g in gt_records if g["has_error"]]

    n_clean = len(clean_only_recs)
    n_err = len(error_only_recs)
    sep_clean_dir = out_dir / "separated" / f"clean_{n_clean}"
    sep_err_dir = out_dir / "separated" / f"error_{n_err}"
    sep_clean_dir.mkdir(parents=True, exist_ok=True)
    sep_err_dir.mkdir(parents=True, exist_ok=True)

    (sep_clean_dir / "annotations_clean_only.json").write_text(
        json.dumps(clean_only_recs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sep_clean_dir / "image_ids.json").write_text(
        json.dumps([r["name"] for r in clean_only_recs], indent=2), encoding="utf-8"
    )
    (sep_err_dir / "annotations_error_only.json").write_text(
        json.dumps(error_only_recs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sep_err_dir / "ground_truth_only.json").write_text(
        json.dumps(gt_error_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sep_err_dir / "image_ids.json").write_text(
        json.dumps([r["name"] for r in error_only_recs], indent=2), encoding="utf-8"
    )

    # Audit metrics
    sel_ids = {r["name"] for r in noisy_records}
    sel_vids = {x.split("-")[0] for x in sel_ids}
    cls_counts_clean = Counter(lab["category"] for r in clean_export for lab in r["labels"])
    cls_counts_noisy = Counter(lab["category"] for r in noisy_records for lab in r["labels"])
    defect_counts = Counter(e["type"] for g in gt_records for e in g["injected_errors"])

    audit = {
        "n_total": len(noisy_records),
        "n_clean": n_clean,
        "n_error": n_err,
        "error_rate_pct": round(100.0 * n_err / max(1, len(noisy_records)), 2),
        "total_injected_defects": int(sum(defect_counts.values())),
        "overlap_reviewed_2k_images": len(sel_ids & exclude_ids),
        "overlap_reviewed_2k_video_prefixes": len(sel_vids & exclude_vids),
        "unique_categories_clean": sorted(cls_counts_clean.keys()),
        "unique_categories_noisy": sorted(cls_counts_noisy.keys()),
        "class_counts_clean": dict(cls_counts_clean),
        "class_counts_noisy": dict(cls_counts_noisy),
        "defect_type_counts": dict(defect_counts),
        "telemetry_mode": "neutral_no_rush_bias",
    }
    (out_dir / "isolation_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    if zip_out is not None:
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out_dir))

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build completely isolated 6-class 30% error BDD100K dataset")
    parser.add_argument("--mode", choices=["local", "kaggle"], default="local")
    parser.add_argument("--target-count", type=int, default=2000)
    parser.add_argument("--error-rate", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", default="exports/reviewed_2k_split_manifest.json")
    parser.add_argument("--clean-json", default="data/annotations_clean.json")
    parser.add_argument("--subset-images", default="data/images_subset_2k")
    parser.add_argument(
        "--supplement-zip",
        default=r"D:\Downloads\bdd100k_6class_2000train_500val_clean.zip",
    )
    parser.add_argument(
        "--kaggle-val-json",
        default="/kaggle/input/solesensei_bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json",
    )
    parser.add_argument(
        "--kaggle-val-images",
        default="/kaggle/input/solesensei_bdd100k/bdd100k/bdd100k/images/100k/val",
    )
    parser.add_argument("--out-dir", default="exports/isolated_6class_2k_30err")
    parser.add_argument("--zip-out", default=r"D:\Downloads\bdd100k_isolated_6class_2k_30err.zip")
    args = parser.parse_args()

    exclude_ids, exclude_vids = load_exclusion_sets(Path(args.manifest))
    if args.mode == "local":
        selected = load_local_disjoint_pool(
            clean_json_path=Path(args.clean_json),
            subset_images_dir=Path(args.subset_images),
            supplement_zip_path=Path(args.supplement_zip),
            exclude_ids=exclude_ids,
            exclude_vids=exclude_vids,
            target_count=args.target_count,
            seed=args.seed,
        )
    else:
        selected = load_kaggle_disjoint_pool(
            val_labels_json=Path(args.kaggle_val_json),
            val_images_dir=Path(args.kaggle_val_images),
            exclude_ids=exclude_ids,
            exclude_vids=exclude_vids,
            target_count=args.target_count,
            seed=args.seed,
        )

    audit = export_isolated_dataset(
        selected_records=selected,
        error_rate=args.error_rate,
        seed=args.seed,
        exclude_ids=exclude_ids,
        exclude_vids=exclude_vids,
        out_dir=Path(args.out_dir),
        zip_out=Path(args.zip_out) if args.zip_out else None,
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
