# %% [markdown]
# > ⚠️ BẢN CŨ — đã được thay bằng notebook `M13_Colab_Data_Train_AutoResume.ipynb`
# > (tự lưu lên Google Drive, chạy tiếp khi bị ngắt, tự đổi tên class person/bike/motor). Giữ lại để tham khảo.
# # Kaggle Cloud Script 01: Stratified BDD100K Subset Builder (2,000 Diverse Frames)
# Mount dataset `solesensei/solesensei_bdd100k` on Kaggle -> Run -> Download `bdd100k_m13_subset_2k.zip` (~380 MB).

# %%
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import zipfile


def build_stratified_bdd100k_subset(
    val_labels_json: str = "/kaggle/input/solesensei_bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json",
    val_images_dir: str = "/kaggle/input/solesensei_bdd100k/bdd100k/bdd100k/images/100k/val",
    output_dir: str = "/kaggle/working/m13_subset",
    target_count: int = 2000,
    seed: int = 42,
) -> str:
    """Select a stratified 2,000-image subset covering day/night, rain/clear, and crowd levels."""
    rng = random.Random(seed)
    items = json.loads(Path(val_labels_json).read_text(encoding="utf-8"))

    buckets: dict[tuple[str, str], list[dict]] = {}
    for item in items:
        attrs = item.get("attributes") or {}
        tod = attrs.get("timeofday", "unknown")
        wth = "adverse" if attrs.get("weather") in {"rainy", "foggy", "snowy"} else "normal"
        buckets.setdefault((tod, wth), []).append(item)

    selected: list[dict] = []
    per_bucket = max(1, target_count // max(1, len(buckets)))
    leftovers: list[dict] = []
    for group in buckets.values():
        rng.shuffle(group)
        selected.extend(group[:per_bucket])
        leftovers.extend(group[per_bucket:])

    rng.shuffle(leftovers)
    selected.extend(leftovers[: max(0, target_count - len(selected))])
    selected = selected[:target_count]

    out_root = Path(output_dir)
    img_out = out_root / "images_subset_2k"
    img_out.mkdir(parents=True, exist_ok=True)

    src_img_root = Path(val_images_dir)
    kept: list[dict] = []
    for idx, item in enumerate(selected):
        src_img = src_img_root / item["name"]
        if src_img.exists():
            shutil.copy2(src_img, img_out / item["name"])
            item["cvat_frame"] = idx
            kept.append(item)

    (out_root / "annotations_clean.json").write_text(
        json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    zip_path = Path(output_dir).parent / "bdd100k_m13_subset_2k.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in out_root.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(out_root))

    print(f"Exported {len(kept)} frames to {zip_path}")
    return str(zip_path)


if __name__ == "__main__":
    build_stratified_bdd100k_subset()
