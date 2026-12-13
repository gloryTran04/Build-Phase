"""Build a Class-Balanced 6-Class BDD100K YOLO dataset (Train + Val) from full BDD100K (70k train / 10k val).

Key idea:
- Instead of random-sampling 2,000 train images (which yields very few `bus`/`truck` boxes),
  prioritize images containing rare classes (`bus`, `truck`, `pedestrian`) while balancing
  daytime/night/adverse-weather scenes.
- Strictly excludes any image IDs reserved for the team's clean Test set (`exclude_ids_json`).
- Outputs ready-to-train YOLO format (`images/{train,val}`, `labels/{train,val}`, `data.yaml`)
  with ONLY the 6 original BDD100K classes:
    0: car, 1: traffic sign, 2: traffic light, 3: pedestrian, 4: truck, 5: bus
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

CLASSES_6 = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES_6)}
RAW_ALIASES = {"person": "pedestrian"}
RARE_WEIGHTS = {
    "bus": 6.0,
    "truck": 3.0,
    "pedestrian": 1.8,
    "traffic light": 0.4,
    "traffic sign": 0.4,
    "car": 0.1,
}


def _norm_cat(raw_cat: str | None) -> str:
    c = str(raw_cat or "")
    return RAW_ALIASES.get(c, c)


def _count_6class_boxes(rec: dict) -> Counter:
    c: Counter = Counter()
    for lbl in rec.get("labels", []) or []:
        cat = _norm_cat(lbl.get("category"))
        if cat in CLS_TO_ID and lbl.get("box2d"):
            c[cat] += 1
    return c


def select_balanced_train_records(
    records: list[dict],
    n_train: int,
    exclude_ids: set[str],
    seed: int = 42,
) -> list[dict]:
    """Select n_train images maximizing rare-class coverage (bus, truck, pedestrian) & lighting diversity."""
    rng = random.Random(seed)
    eligible = []
    for rec in records:
        name = str(rec.get("name", ""))
        if not name or name in exclude_ids:
            continue
        counts = _count_6class_boxes(rec)
        if sum(counts.values()) == 0:
            continue
        attrs = rec.get("attributes") or {}
        tod = str(attrs.get("timeofday", "daytime")).lower()
        weather = str(attrs.get("weather", "clear")).lower()
        is_hard_env = tod in {"night", "dawn/dusk"} or weather in {"rainy", "snowy", "foggy"}

        # Score prioritizes images rich in bus, truck, pedestrian + small bonus for night/rain diversity
        rare_score = (
            min(counts["bus"], 4) * RARE_WEIGHTS["bus"]
            + min(counts["truck"], 5) * RARE_WEIGHTS["truck"]
            + min(counts["pedestrian"], 6) * RARE_WEIGHTS["pedestrian"]
            + (1.5 if is_hard_env else 0.0)
            + rng.uniform(0.0, 0.5)
        )
        eligible.append(
            (rare_score, counts["bus"] > 0, counts["truck"] > 0, counts["pedestrian"] > 0, is_hard_env, rec)
        )

    if len(eligible) <= n_train:
        return [x[5] for x in eligible]

    # Allocate quotas: ~35% bus-rich, ~30% truck-rich, ~20% pedestrian/night-rich, ~15% natural random
    q_bus = int(n_train * 0.35)
    q_truck = int(n_train * 0.30)
    q_ped = int(n_train * 0.20)

    selected: list[dict] = []
    used: set[str] = set()

    def _take(pool: list, limit: int) -> None:
        for item in pool:
            if len(selected) >= n_train or limit <= 0:
                break
            name = str(item[5]["name"])
            if name in used:
                continue
            used.add(name)
            selected.append(item[5])
            limit -= 1

    eligible_sorted = sorted(eligible, key=lambda x: x[0], reverse=True)
    _take([x for x in eligible_sorted if x[1]], q_bus)
    _take([x for x in eligible_sorted if x[2]], q_truck)
    _take([x for x in eligible_sorted if x[3] or x[4]], q_ped)

    # Fill remainder with natural random distribution so car/signs/daytime stay well-calibrated
    rest = [x for x in eligible if str(x[5]["name"]) not in used]
    rng.shuffle(rest)
    _take(rest, n_train - len(selected))

    rng.shuffle(selected)
    return selected


def select_natural_val_records(
    records: list[dict],
    n_val: int,
    exclude_ids: set[str],
    seed: int = 42,
) -> list[dict]:
    """Select n_val natural-distribution images strictly disjoint from Train and Test."""
    rng = random.Random(seed + 1)
    eligible = [
        rec
        for rec in records
        if str(rec.get("name", "")) not in exclude_ids and sum(_count_6class_boxes(rec).values()) > 0
    ]
    rng.shuffle(eligible)
    return eligible[:n_val]


def write_yolo_split(
    records: list[dict],
    src_img_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    img_w: float = 1280.0,
    img_h: float = 720.0,
) -> tuple[int, Counter]:
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    cls_counts: Counter = Counter()

    # Recursively index all .jpg files (handles solesensei_bdd100k train/trainA & train/trainB subfolders!)
    img_lookup = {p.name: p for p in src_img_dir.rglob("*.jpg")}
    copied_imgs = 0

    for rec in records:
        name = str(rec["name"])
        src = img_lookup.get(name)
        if src is None or not src.exists():
            continue
        shutil.copy2(src, out_img_dir / name)
        copied_imgs += 1

        lines: list[str] = []
        for lbl in rec.get("labels", []) or []:
            cat = _norm_cat(lbl.get("category"))
            b2 = lbl.get("box2d")
            if cat not in CLS_TO_ID or not b2:
                continue
            cid = CLS_TO_ID[cat]
            x1, y1, x2, y2 = float(b2["x1"]), float(b2["y1"]), float(b2["x2"]), float(b2["y2"])
            xc = max(0.0, min(1.0, ((x1 + x2) * 0.5) / img_w))
            yc = max(0.0, min(1.0, ((y1 + y2) * 0.5) / img_h))
            bw = max(0.0, min(1.0, (x2 - x1) / img_w))
            bh = max(0.0, min(1.0, (y2 - y1) / img_h))
            if bw > 0.0 and bh > 0.0:
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                cls_counts[cat] += 1

        (out_lbl_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    return copied_imgs, cls_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build class-balanced 6-class BDD100K YOLO Train + Val dataset")
    parser.add_argument("--train-json", required=True, help="Path to bdd100k_labels_images_train.json (70k)")
    parser.add_argument("--train-images", required=True, help="Path to bdd100k/images/100k/train")
    parser.add_argument("--val-json", required=True, help="Path to bdd100k_labels_images_val.json (10k)")
    parser.add_argument("--val-images", required=True, help="Path to bdd100k/images/100k/val")
    parser.add_argument("--exclude-test-json", default="", help="Optional JSON list of reserved test image_ids")
    parser.add_argument("--n-train", type=int, default=2000, help="Number of class-balanced train images")
    parser.add_argument("--n-val", type=int, default=500, help="Number of natural val images")
    parser.add_argument("--out-dir", default="bdd100k_6class_balanced_yolo", help="Output YOLO dataset directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exclude_ids: set[str] = set()
    if args.exclude_test_json and Path(args.exclude_test_json).exists():
        raw_ex = json.loads(Path(args.exclude_test_json).read_text(encoding="utf-8"))
        if isinstance(raw_ex, list):
            for x in raw_ex:
                exclude_ids.add(str(x["name"]) if isinstance(x, dict) and "name" in x else str(x))

    train_recs_all = json.loads(Path(args.train_json).read_text(encoding="utf-8"))
    val_recs_all = json.loads(Path(args.val_json).read_text(encoding="utf-8"))

    sel_train = select_balanced_train_records(train_recs_all, args.n_train, exclude_ids, seed=args.seed)
    train_ids = {str(r["name"]) for r in sel_train}
    sel_val = select_natural_val_records(val_recs_all, args.n_val, exclude_ids | train_ids, seed=args.seed)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    tr_copied, tr_counts = write_yolo_split(
        sel_train, Path(args.train_images), out_dir / "images" / "train", out_dir / "labels" / "train"
    )
    va_copied, va_counts = write_yolo_split(
        sel_val, Path(args.val_images), out_dir / "images" / "val", out_dir / "labels" / "val"
    )

    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"nc: {len(CLASSES_6)}\n"
        f"names: {CLASSES_6}\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"Built balanced 6-class YOLO dataset at: {out_dir}")
    print(f"  Train ({tr_copied}/{len(sel_train)} imgs copied): {dict(tr_counts)}")
    print(f"  Val   ({va_copied}/{len(sel_val)} imgs copied): {dict(va_counts)}")


if __name__ == "__main__":
    main()
