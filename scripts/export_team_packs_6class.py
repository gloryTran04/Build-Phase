"""Export 5 balanced CVAT + SpotlightQC review packages (400 frames each) across 2,000 BDD100K images
using the optimized 6-class schema (vehicle, traffic sign, traffic light, pedestrian, two_wheeler, rider).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.config import load_config
from src.cvat_bridge.client import export_frames_to_cvat_xml
from src.data.bdd100k_parser import parse_bdd100k_json, save_frames_to_bdd100k_json
from src.evaluation.metrics import evaluate_ranking_metrics
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import build_ranked_review_queue
from src.schemas import BBoxAnnotation, ErrorGroundTruth, FrameRecord, ModelPrediction
from src.signals.extractor import extract_batch_signals
from src.signals.geometry_rules import compute_iou

CLASSES_6 = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]
KEEP_SET_6 = set(CLASSES_6)
DROPPED_4 = ["train", "motorcycle", "rider", "bicycle"]


def _filter_class_probs(probs: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in (probs or {}).items():
        if str(k).startswith("__") or k in KEEP_SET_6:
            out[k] = float(v)
    return out


def _build_6class_config(base_cfg: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["bdd100k"]["classes"] = list(CLASSES_6)
    cfg["bdd100k"]["safety_weights"] = {
        "pedestrian": 2.2,
        "traffic light": 1.5,
        "traffic sign": 1.4,
        "bus": 1.3,
        "truck": 1.2,
        "car": 1.0,
    }
    cfg["bdd100k"]["confusion_pairs"] = [
        ["car", "truck"],
        ["truck", "bus"],
        ["traffic light", "traffic sign"],
    ]
    cfg["signals"]["base_class_thresholds"] = {
        "pedestrian": 0.62,
        "car": 0.84,
        "truck": 0.70,
        "bus": 0.70,
        "traffic light": 0.64,
        "traffic sign": 0.66,
    }
    cfg["signals"]["per_class_good_boundary_iou"] = {
        "traffic light": 0.48,
        "traffic sign": 0.54,
        "pedestrian": 0.54,
        "car": 0.60,
        "truck": 0.62,
        "bus": 0.62,
    }
    cfg["signals"]["geometry_guideline"]["same_class_overlap_groups"] = [["car", "truck", "bus"]]
    return cfg


def _filter_and_preclean_frames(frames: list[FrameRecord]) -> tuple[list[FrameRecord], dict[str, int]]:
    stats = {"dropped_rare_anns": 0, "auto_removed_exact_dups": 0, "dropped_rare_preds": 0}
    out: list[FrameRecord] = []

    for fr in frames:
        # 1. Keep only the 6 original BDD100K classes (no renaming)
        kept_raw_anns: list[BBoxAnnotation] = []
        for a in fr.annotations:
            if a.category not in KEEP_SET_6:
                stats["dropped_rare_anns"] += 1
                continue
            kept_raw_anns.append(
                BBoxAnnotation(
                    ann_id=a.ann_id,
                    category=a.category,
                    bbox=list(a.bbox),
                    occluded=a.occluded,
                    truncated=a.truncated,
                )
            )

        # 2. AI-assisted auto-clean: remove exact same-class duplicates (IoU >= 0.85)
        kept_anns: list[BBoxAnnotation] = []
        for cand in kept_raw_anns:
            is_exact_dup = any(
                cur.category == cand.category and compute_iou(cur.bbox, cand.bbox) >= 0.85
                for cur in kept_anns
            )
            if is_exact_dup:
                stats["auto_removed_exact_dups"] += 1
            else:
                kept_anns.append(cand)

        # 3. Filter predictions to the same 6 classes
        kept_preds: list[ModelPrediction] = []
        for p in fr.predictions:
            if p.category not in KEEP_SET_6:
                stats["dropped_rare_preds"] += 1
                continue
            kept_preds.append(
                ModelPrediction(
                    pred_id=p.pred_id,
                    category=p.category,
                    bbox=list(p.bbox),
                    confidence=p.confidence,
                    class_probs=_filter_class_probs(p.class_probs),
                    source=p.source,
                )
            )

        out.append(
            FrameRecord(
                image_id=fr.image_id,
                cvat_frame=fr.cvat_frame,
                width=fr.width,
                height=fr.height,
                image_path=fr.image_path,
                scene_attrs=fr.scene_attrs,
                annotations=kept_anns,
                predictions=kept_preds,
            )
        )
    return out, stats


def _strip_scene_tags_in_xml(xml_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for img_el in root.findall(".//image"):
        for tag_el in list(img_el.findall("tag")):
            img_el.remove(tag_el)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    base_cfg = load_config()
    cfg6 = _build_6class_config(base_cfg)

    data_dir = REPO / "data"
    img_dir = data_dir / "images_subset_2k"
    pred_path = data_dir / "model_predictions.parquet"
    gt_path = data_dir / "ground_truth_errors.json"

    raw_frames = parse_bdd100k_json(
        data_dir / "annotations_noisy_eval.json",
        images_dir=img_dir,
        predictions_parquet=pred_path,
    )
    frames6, clean_stats = _filter_and_preclean_frames(raw_frames)
    print("Pre-clean 6-class stats:", clean_stats)

    # Filter ground truths to the 6 original BDD100K classes
    gt_raw = json.loads(gt_path.read_text(encoding="utf-8"))
    gts6: list[ErrorGroundTruth] = []
    for item in gt_raw:
        errs = [
            dict(e)
            for e in item.get("injected_errors", [])
            if (e.get("category") is None or e.get("category") in KEEP_SET_6)
        ]
        gts6.append(
            ErrorGroundTruth(
                image_id=item["image_id"],
                has_error=len(errs) > 0,
                has_safety_critical_error=any(
                    e.get("category") == "pedestrian" for e in errs
                ),
                injected_errors=errs,
            )
        )

    # Extract 6-class signals & 5-fold OOF scores
    feat_df, reasons_map = extract_batch_signals(frames6, cfg6)
    ranker = SpotlightQCMetaRanker(random_state=42)
    oof_scores = ranker.fit_predict_oof(feat_df, gts6, n_splits=5)

    # Pure-vision OOF check
    df_vis = feat_df.copy()
    for col in df_vis.columns:
        if col.startswith("tel_"):
            df_vis[col] = 0.0
    oof_vis = ranker.fit_predict_oof(df_vis, gts6, n_splits=5)

    eval_tel = evaluate_ranking_metrics(oof_scores, frames6, gts6, cfg6, method_name="6-Class SpotlightQC (With-Telemetry)")
    eval_vis = evaluate_ranking_metrics(oof_vis, frames6, gts6, cfg6, method_name="6-Class SpotlightQC (Pure-Vision CVAT)")
    print("6-Class With-Telemetry:", json.dumps(eval_tel, indent=2))
    print("6-Class Pure-Vision:", json.dumps(eval_vis, indent=2))

    # Build full ranked queue (sorted highest risk -> lowest risk)
    queue = build_ranked_review_queue(frames6, feat_df, reasons_map, oof_vis, cfg6)
    frame_by_id = {f.image_id: f for f in frames6}

    # Stratified round-robin split across 5 team members so every member gets equal high-risk & clean workload
    member_names = ["bang", "vinh", "chau", "thai", "giang"]
    n_members = len(member_names)
    member_queues: list[list] = [[] for _ in range(n_members)]
    for idx, q_item in enumerate(queue):
        member_queues[idx % n_members].append(q_item)

    export_root = REPO / "exports" / "team_6class_5members"
    if export_root.exists():
        shutil.rmtree(export_root)
    export_root.mkdir(parents=True, exist_ok=True)

    # Read original parquet once to slice cleanly per member
    df_pq = pd.read_parquet(pred_path)
    df_pq = df_pq[df_pq["category"].isin(KEEP_SET_6)].copy()

    manifest: dict[str, object] = {
        "classes": CLASSES_6,
        "dropped_classes": DROPPED_4,
        "preclean_stats": clean_stats,
        "metrics_with_telemetry": eval_tel,
        "metrics_pure_vision_cvat": eval_vis,
        "members": [],
    }

    for m_idx, m_name in enumerate(member_names):
        m_dir = export_root / m_name
        m_img_dir = m_dir / "images"
        m_img_dir.mkdir(parents=True, exist_ok=True)

        m_q = member_queues[m_idx]
        m_frames: list[FrameRecord] = []
        csv_rows: list[dict[str, object]] = []
        issues_payload: list[dict[str, object]] = []

        for local_idx, q_item in enumerate(m_q):
            fr = frame_by_id[q_item.image_id]
            src_img = img_dir / fr.image_id
            if src_img.exists():
                shutil.copy2(src_img, m_img_dir / fr.image_id)
            m_frames.append(
                FrameRecord(
                    image_id=fr.image_id,
                    cvat_frame=local_idx,
                    width=fr.width,
                    height=fr.height,
                    image_path=str(m_img_dir / fr.image_id),
                    scene_attrs=fr.scene_attrs,
                    annotations=fr.annotations,
                    predictions=fr.predictions,
                )
            )
            reason_txt = " | ".join(f"[{r.issue_type}] {r.message_vi}" for r in q_item.reasons)
            csv_rows.append(
                {
                    "thu_tu_uu_tien": local_idx + 1,
                    "cvat_frame_id": local_idx,
                    "image_id": fr.image_id,
                    "risk_score": round(q_item.risk_score, 1),
                    "priority_tier": q_item.priority_tier,
                    "so_box_6class": len(fr.annotations),
                    "so_canh_bao": len(q_item.reasons),
                    "chi_tiet_loi": reason_txt,
                }
            )
            if q_item.reasons:
                issues_payload.append(
                    {
                        "cvat_frame": local_idx,
                        "image_id": fr.image_id,
                        "risk_score": round(q_item.risk_score, 1),
                        "reasons": [
                            {
                                "issue_type": r.issue_type,
                                "severity": r.severity,
                                "bbox_hint": r.bbox_hint,
                                "annotation_id": r.annotation_id,
                                "message_vi": r.message_vi,
                            }
                            for r in q_item.reasons
                        ],
                    }
                )

        # Save BDD100K JSON, CVAT XML, Parquet predictions, CSV priority list, JSON issues
        save_frames_to_bdd100k_json(m_frames, m_dir / "annotations_bdd100k.json")
        xml_path = m_dir / "annotations_cvat.xml"
        export_frames_to_cvat_xml(m_frames, xml_path)
        _strip_scene_tags_in_xml(xml_path)

        m_img_ids = {f.image_id for f in m_frames}
        df_pq[df_pq["image_id"].isin(m_img_ids)].to_parquet(m_dir / "predictions.parquet", index=False)
        pd.DataFrame(csv_rows).to_csv(m_dir / "spotlight_review_queue.csv", index=False, encoding="utf-8-sig")
        (m_dir / "spotlight_issues.json").write_text(
            json.dumps(issues_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        guide = (
            f"# Gói Duyệt Nhãn `{m_name}` (400 ảnh BDD100K — 6 Class Gốc Quan Trọng)\n\n"
            f"- **6 Class giữ nguyên tên gốc BDD100K:** `car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus`\n"
            f"- **Đã xử lý tự động:** Xóa 4 class hiếm (`train`, `motorcycle`, `rider`, `bicycle`), xóa sẵn box trùng lặp `IoU >= 0.85`.\n\n"
            f"## Cách 1: Kéo lên CVAT để duyệt & sửa trực tiếp\n"
            f"1. Mở CVAT (`http://localhost:8080`) -> **Create Task**.\n"
            f"2. Tạo 6 label: `car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus` (mỗi label thêm checkbox `occluded`, `truncated`).\n"
            f"3. Kéo toàn bộ thư mục `images/` vào Task.\n"
            f"4. Sau khi tạo Task xong -> **Upload annotations -> CVAT 1.1** -> chọn file `annotations_cvat.xml`.\n"
            f"5. Mở `spotlight_review_queue.csv` từ trên xuống dưới (đã xếp sẵn từ ảnh rủi ro cao nhất xuống thấp nhất) để sửa ưu tiên **80 ảnh đầu (Top 20%)**.\n\n"
            f"## Cách 2: Mở bằng SpotlightQC Web UI (Tab 3)\n"
            f"1. Mở SpotlightQC -> vào **Tab 3 (Kiểm duyệt Batch Mới)**.\n"
            f"2. Upload file `annotations_bdd100k.json` (hoặc `annotations_cvat.xml`) và `predictions.parquet`.\n"
        )
        (m_dir / "HUONG_DAN_REVIEW.md").write_text(guide, encoding="utf-8")

        # Create ready-to-share zip archive per member
        zip_path = export_root / f"{m_name}_bdd100k_6class_400imgs.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(m_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(m_dir)))

        n_top_issues = sum(1 for row in csv_rows[:80] if int(row["so_canh_bao"]) > 0)
        manifest["members"].append(
            {
                "member": m_name,
                "n_frames": len(m_frames),
                "total_boxes": sum(len(f.annotations) for f in m_frames),
                "frames_with_issues": len(issues_payload),
                "top80_with_issues": n_top_issues,
                "zip_path": str(zip_path),
                "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
            }
        )

    (export_root / "TEAM_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nExported 5 member packages to:", export_root)
    print(json.dumps(manifest["members"], indent=2))


if __name__ == "__main__":
    main()
