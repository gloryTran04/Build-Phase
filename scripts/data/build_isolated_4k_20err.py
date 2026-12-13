"""Build a brand-new 4,000-image 6-class benchmark with exact 20.0% error injection.

Reads clean 4,000-image labels and cached YOLO26m+SAHI predictions from
`exports/isolated_6class_4k_30err/` (read-only, never modified) and writes
a completely separate 20%-error benchmark into `exports/isolated_6class_4k_20err/`.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_4K_DIR = REPO_ROOT / "exports" / "isolated_6class_4k_30err"
OUT_DIR = REPO_ROOT / "exports" / "isolated_6class_4k_20err"

CONFUSION_SWAPS_6: dict[str, str] = {
    "car": "truck",
    "truck": "bus",
    "bus": "truck",
    "traffic light": "traffic sign",
    "traffic sign": "traffic light",
}
SAFETY_CLASSES_6: set[str] = {"pedestrian", "traffic light", "traffic sign"}


def _box_ioa(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    return inter / area_a


def build_4k_20err_dataset(seed: int = 42, error_rate: float = 0.20) -> dict:
    clean_src = SRC_4K_DIR / "all_eval" / "annotations_clean_6cls.json"
    pq_src = SRC_4K_DIR / "model_predictions_yolo26m_4k_with_sahi.parquet"
    if not clean_src.exists():
        raise FileNotFoundError(f"Missing clean 4k annotations: {clean_src}")
    if not pq_src.exists():
        raise FileNotFoundError(f"Missing 4k predictions parquet: {pq_src}")

    clean_records: list[dict] = json.loads(clean_src.read_text(encoding="utf-8"))
    n_total = len(clean_records)
    assert n_total == 4000, f"Expected 4000 clean records, got {n_total}"

    rng = np.random.default_rng(seed)
    n_err = int(round(n_total * error_rate))

    comp_weights = np.empty(n_total, dtype=np.float64)
    for i, rec in enumerate(clean_records):
        attrs = rec.get("attributes") or {}
        night_pen = 1.30 if attrs.get("timeofday") == "night" else 1.0
        rain_pen = 1.20 if attrs.get("weather") in {"rainy", "foggy", "snowy"} else 1.0
        crowd_pen = 1.0 + 0.025 * len(rec.get("labels", []))
        comp_weights[i] = night_pen * rain_pen * crowd_pen
    comp_probs = comp_weights / comp_weights.sum()
    err_indices = set(int(i) for i in rng.choice(n_total, size=n_err, replace=False, p=comp_probs))

    noisy_records: list[dict] = []
    gt_records: list[dict] = []

    defect_names = [
        "MISSING_OBJECT",
        "CLASS_CONFUSION",
        "BOUNDARY_MISMATCH",
        "OCCLUSION_CONFLICT",
        "TRUNCATION_CONFLICT",
        "DUPLICATE_BOX",
    ]
    defect_probs = [0.36, 0.22, 0.18, 0.10, 0.08, 0.06]

    for idx, rec in enumerate(clean_records):
        rec_copy = {
            "name": rec["name"],
            "cvat_frame": int(rec.get("cvat_frame", idx)),
            "attributes": dict(rec.get("attributes") or {}),
            "labels": copy.deepcopy(rec.get("labels", [])),
        }
        w = float(rec.get("width", 1280))
        h = float(rec.get("height", 720))
        labels = rec_copy["labels"]

        # Neutral timing telemetry across clean & error frames (zero synthetic rush bias)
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

        n_defects = int(rng.choice([1, 2, 3], p=[0.55, 0.32, 0.13]))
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
            cands = [
                lab
                for lab in avail
                if (lab["box2d"]["x2"] - lab["box2d"]["x1"]) >= 10.0
                and (lab["box2d"]["y2"] - lab["box2d"]["y1"]) >= 10.0
            ]
            if not cands:
                return False
            victim = cands[int(rng.integers(0, len(cands)))]
            b = victim["box2d"]
            bw = b["x2"] - b["x1"]
            bh = b["y2"] - b["y1"]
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
            if len(labels) < 2:
                return False
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            cands = []
            for lab in avail:
                if not bool(lab["attributes"].get("occluded", False)):
                    continue
                b = lab["box2d"]
                area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
                if area < 1500.0:
                    continue
                lb = [b["x1"], b["y1"], b["x2"], b["y2"]]
                max_ioa = max(
                    _box_ioa(lb, [o["box2d"]["x1"], o["box2d"]["y1"], o["box2d"]["x2"], o["box2d"]["y2"]])
                    for o in labels
                    if o["id"] != lab["id"]
                )
                if max_ioa >= 0.45:
                    cands.append(lab)
            if not cands:
                return False
            victim = cands[int(rng.integers(0, len(cands)))]
            victim["attributes"]["occluded"] = False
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

        def _try_truncation() -> bool:
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            cands = []
            for lab in avail:
                if not bool(lab["attributes"].get("truncated", False)):
                    continue
                b = lab["box2d"]
                area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
                if area < 1200.0:
                    continue
                if b["x1"] <= 4.0 or b["x2"] >= w - 4.0 or b["y2"] >= h - 4.0:
                    cands.append(lab)
            if not cands:
                return False
            victim = cands[int(rng.integers(0, len(cands)))]
            victim["attributes"]["truncated"] = False
            used_ids.add(victim["id"])
            b = victim["box2d"]
            injected.append(
                {
                    "type": "TRUNCATION_CONFLICT",
                    "ann_id": victim["id"],
                    "category": victim["category"],
                    "bbox": [b["x1"], b["y1"], b["x2"], b["y2"]],
                    "safety_critical": victim["category"] in SAFETY_CLASSES_6,
                }
            )
            return True

        def _try_duplicate() -> bool:
            nonlocal next_ann_id
            avail = [lab for lab in labels if lab["id"] not in used_ids]
            if not avail:
                return False
            src = avail[int(rng.integers(0, len(avail)))]
            sb = src["box2d"]
            nx1 = max(0.0, min(w - 6.0, sb["x1"] + float(rng.uniform(-6.0, 6.0))))
            ny1 = max(0.0, min(h - 6.0, sb["y1"] + float(rng.uniform(-6.0, 6.0))))
            nx2 = max(nx1 + 5.0, min(w, sb["x2"] + float(rng.uniform(-6.0, 6.0))))
            ny2 = max(ny1 + 5.0, min(h, sb["y2"] + float(rng.uniform(-6.0, 6.0))))
            new_id = next_ann_id
            next_ann_id += 1
            labels.append(
                {
                    "id": new_id,
                    "category": src["category"],
                    "attributes": copy.deepcopy(src["attributes"]),
                    "box2d": {
                        "x1": round(nx1, 2),
                        "y1": round(ny1, 2),
                        "x2": round(nx2, 2),
                        "y2": round(ny2, 2),
                    },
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

        handlers = {
            "MISSING_OBJECT": _try_missing,
            "CLASS_CONFUSION": _try_swap,
            "BOUNDARY_MISMATCH": _try_boundary,
            "OCCLUSION_CONFLICT": _try_occlusion,
            "TRUNCATION_CONFLICT": _try_truncation,
            "DUPLICATE_BOX": _try_duplicate,
        }

        for _ in range(n_defects):
            choice = str(rng.choice(defect_names, p=defect_probs))
            if not handlers[choice]():
                for fb in ("BOUNDARY_MISMATCH", "MISSING_OBJECT", "CLASS_CONFUSION", "DUPLICATE_BOX"):
                    if handlers[fb]():
                        break

        if not injected:
            for fb in ("BOUNDARY_MISMATCH", "MISSING_OBJECT", "CLASS_CONFUSION", "DUPLICATE_BOX"):
                if handlers[fb]():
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

    all_eval_dir = OUT_DIR / "all_eval"
    all_eval_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clean_src, all_eval_dir / "annotations_clean_6cls.json")
    shutil.copy2(pq_src, OUT_DIR / "model_predictions_yolo26m_4k_with_sahi.parquet")

    (all_eval_dir / "annotations_noisy_6cls_20err.json").write_text(
        json.dumps(noisy_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (all_eval_dir / "ground_truth_errors.json").write_text(
        json.dumps(gt_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    clean_only = [r for r, g in zip(noisy_records, gt_records) if not g["has_error"]]
    err_only = [r for r, g in zip(noisy_records, gt_records) if g["has_error"]]
    gt_err_only = [g for g in gt_records if g["has_error"]]

    sep_clean_dir = OUT_DIR / "separated" / f"clean_{len(clean_only)}"
    sep_err_dir = OUT_DIR / "separated" / f"error_{len(err_only)}"
    sep_clean_dir.mkdir(parents=True, exist_ok=True)
    sep_err_dir.mkdir(parents=True, exist_ok=True)

    (sep_clean_dir / "annotations_clean_only.json").write_text(
        json.dumps(clean_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sep_clean_dir / "image_ids.json").write_text(
        json.dumps([r["name"] for r in clean_only], indent=2), encoding="utf-8"
    )
    (sep_err_dir / "annotations_error_only.json").write_text(
        json.dumps(err_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sep_err_dir / "ground_truth_only.json").write_text(
        json.dumps(gt_err_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sep_err_dir / "image_ids.json").write_text(json.dumps([r["name"] for r in err_only], indent=2), encoding="utf-8")

    defect_counts = Counter(e["type"] for g in gt_records for e in g["injected_errors"])
    audit = {
        "source_clean_json": str(clean_src),
        "images_dir_ref": str(SRC_4K_DIR / "all_eval" / "images"),
        "n_total": len(noisy_records),
        "n_clean": len(clean_only),
        "n_error": len(err_only),
        "error_rate_pct": round(100.0 * len(err_only) / len(noisy_records), 2),
        "total_injected_defects": int(sum(defect_counts.values())),
        "defect_type_counts": dict(defect_counts),
        "telemetry_mode": "neutral_no_rush_bias",
    }
    (OUT_DIR / "audit_summary.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    summary = build_4k_20err_dataset(seed=42, error_rate=0.20)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
