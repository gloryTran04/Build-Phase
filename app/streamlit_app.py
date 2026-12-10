"""SpotlightQC (M13) Interactive Web Application for Reviewers & QC Leads."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import run_full_benchmark_pipeline
from src.config import load_config
from src.cvat_bridge.client import parse_cvat_xml
from src.cvat_bridge.live_sync import (
    CVATConnectionConfig,
    audit_cvat_frames_and_build_queue,
    build_cvat_import_zip,
    create_cvat_task_with_real_data,
    pull_cvat_job_as_frames,
    push_suspect_issues_to_cvat,
    test_cvat_connection,
)
from src.data.bdd100k_parser import parse_bdd100k_json
from src.inference.local_detector import (
    audit_single_image_with_cccl,
    build_frame_from_uploaded_image,
    discover_local_models,
    predict_image_to_predictions,
)
from src.ranker.active_learning import ActiveLabelCleaningEngine
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import (
    build_ranked_review_queue,
    compute_smart_stopping_summary,
    recompute_queue_with_dismissed_patterns,
)
from src.signals.domain_adaptation import assign_frame_domain
from src.signals.extractor import extract_batch_signals
from src.signals.geometry_rules import evaluate_geometry_and_attribute_rules
from src.signals.prelabel_diff import evaluate_prelabel_human_diff
from src.visualizer import render_spotlight_overlay

st.set_page_config(
    page_title="SpotlightQC — M13 Reviewer Prioritization Assistant",
    page_icon="🎯",
    layout="wide",
)


@st.cache_data(show_spinner="Đang nạp dữ liệu BDD100K & tính toán 4 luồng tín hiệu rủi ro...")
def load_or_build_workspace_data() -> dict:
    config = load_config()
    data_dir = PROJECT_ROOT / "data"
    out_dir = PROJECT_ROOT / "outputs"

    if not (out_dir / "benchmark_summary.json").exists() or not (
        data_dir / "annotations_noisy_eval.json"
    ).exists():
        run_full_benchmark_pipeline(n_frames=500, error_rate=0.20)

    frames = parse_bdd100k_json(
        data_dir / "annotations_noisy_eval.json",
        images_dir=data_dir / "images_subset_2k",
        predictions_parquet=data_dir / "model_predictions.parquet",
    )
    feature_df, reasons_map = extract_batch_signals(frames, config)
    ranker = SpotlightQCMetaRanker.load(out_dir / "ranker_model.joblib")
    probs, uncertainties = ranker.predict_scores_with_uncertainty(feature_df)
    queue = build_ranked_review_queue(frames, feature_df, reasons_map, probs, config)
    unc_by_id = dict(zip(feature_df["image_id"].tolist(), uncertainties.tolist()))
    for q_it in queue:
        q_it.feature_dict["epistemic_uncertainty"] = round(float(unc_by_id.get(q_it.image_id, 0.15)), 4)

    summary = json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    gain_df = pd.read_csv(out_dir / "gain_curves.csv")
    imp_df = pd.read_csv(out_dir / "feature_importances.csv")
    al_curve_path = out_dir / "active_learning_curve.csv"
    al_curve_df = pd.read_csv(al_curve_path) if al_curve_path.exists() else pd.DataFrame()
    cd_path = out_dir / "cross_domain_ablation.csv"
    cross_domain_df = pd.read_csv(cd_path) if cd_path.exists() else pd.DataFrame()
    gt_list = json.loads((data_dir / "ground_truth_errors.json").read_text(encoding="utf-8"))
    gt_map = {item["image_id"]: item for item in gt_list}

    frames_by_id = {f.image_id: f for f in frames}
    return {
        "config": config,
        "frames_by_id": frames_by_id,
        "feature_df": feature_df,
        "base_probs": probs,
        "uncertainties": uncertainties,
        "base_queue": queue,
        "summary": summary,
        "gain_df": gain_df,
        "imp_df": imp_df,
        "al_curve_df": al_curve_df,
        "cross_domain_df": cross_domain_df,
        "gt_map": gt_map,
    }


def _tier_badge(tier: str) -> str:
    return {
        "CRITICAL": "🔴 CRITICAL",
        "HIGH": "🟠 HIGH",
        "MEDIUM": "🟡 MEDIUM",
        "LOW": "🟢 LOW",
    }.get(tier, tier)


def _classify_frame_severity(item) -> tuple[str, int, int]:
    """Phân loại frame thành Lỗi Nặng / Lỗi Nhẹ / Đạt chuẩn dựa trên các lỗi phát hiện."""
    heavy = sum(1 for r in item.reasons if r.severity in {"CRITICAL", "HIGH"})
    light = sum(1 for r in item.reasons if r.severity in {"MEDIUM", "LOW"})
    if heavy > 0 or item.priority_tier in {"CRITICAL", "HIGH"}:
        return "🔴 Lỗi Nặng", heavy, light
    if light > 0 or item.priority_tier == "MEDIUM":
        return "🟡 Lỗi Nhẹ", heavy, light
    return "🟢 Đạt chuẩn", 0, 0


ALL_12_DEFECT_DETECTORS: dict[str, str] = {
    "MISSING_OBJECT": "MISSING_OBJECT — Bỏ sót vật thể (SAHI / Tối)",
    "CLASS_CONFUSION": "CLASS_CONFUSION — Gán nhầm nhãn (Cleanlab)",
    "BOUNDARY_MISMATCH": "BOUNDARY_MISMATCH — Vẽ khung rộng / cắt hụt thân",
    "GHOST_BOX": "GHOST_BOX — Vẽ thừa hộp ma / Bóng lóa",
    "OCCLUSION_CONFLICT": "OCCLUSION_CONFLICT — Quên tích bị che (occluded)",
    "TRUNCATION_CONFLICT": "TRUNCATION_CONFLICT — Quên tích chạm mép (truncated)",
    "DUPLICATE_BOX": "DUPLICATE_BOX — Vẽ đúp 2 khung trùng nhau",
    "PERSPECTIVE_OUTLIER": "PERSPECTIVE_OUTLIER — Sai quy luật phối cảnh",
    "RUSHED_ANNOTATION": "RUSHED_ANNOTATION — Tốc độ gán vội bất thường",
    "ACCIDENTAL_DELETION": "ACCIDENTAL_DELETION — Lỡ tay xóa box Pre-label",
    "SUSPECT_RECLASSIFY": "SUSPECT_RECLASSIFY — Sửa nhầm nhãn Pre-label",
    "RUBBER_STAMP_SUBMISSION": "RUBBER_STAMP_SUBMISSION — Nộp ẩu không sửa bài",
}


def _reason_severity_vn(severity: str) -> str:
    return "🔴 Lỗi Nặng" if severity in {"CRITICAL", "HIGH"} else "🟡 Lỗi Nhẹ"


def _lookup_recall_at_budget(gain_df: pd.DataFrame, method_keyword: str, budget_pct: float) -> float | None:
    if gain_df is None or gain_df.empty or "method" not in gain_df.columns:
        return None
    sub = gain_df[gain_df["method"].astype(str).str.contains(method_keyword, case=False, regex=False)]
    if sub.empty:
        return None
    latest_method = sub["method"].iloc[-1]
    curve = sub[sub["method"] == latest_method].sort_values("reviewed_pct")
    if curve.empty:
        return None
    idx = (curve["reviewed_pct"] - float(budget_pct)).abs().idxmin()
    return float(curve.loc[idx, "captured_error_pct"])


def main() -> None:
    if "dismissed_patterns" not in st.session_state:
        st.session_state.dismissed_patterns = set()
    if "review_decisions" not in st.session_state:
        st.session_state.review_decisions = {}
    if "cvat_task_id" not in st.session_state:
        st.session_state.cvat_task_id = int(load_config().get("cvat", {}).get("default_task_id", 101))
    if "cvat_job_id" not in st.session_state:
        st.session_state.cvat_job_id = int(load_config().get("cvat", {}).get("default_job_id", 201))
    if "cvat_live_data" not in st.session_state:
        st.session_state.cvat_live_data = None
    if "use_cvat_live_workspace" not in st.session_state:
        st.session_state.use_cvat_live_workspace = False
    if "user_budget_pct" not in st.session_state:
        st.session_state.user_budget_pct = int(load_config().get("triage", {}).get("default_review_budget_pct", 20))
    if "min_risk_cutoff" not in st.session_state:
        st.session_state.min_risk_cutoff = 50.0

    bundle = load_or_build_workspace_data()
    config = bundle["config"]
    frames_by_id = bundle["frames_by_id"]
    summary = bundle["summary"]
    gt_map = bundle["gt_map"]
    base_queue = bundle["base_queue"]
    cvat_existing_issues: dict[int, list[dict]] = {}

    if st.session_state.use_cvat_live_workspace and st.session_state.cvat_live_data is not None:
        live_pkg = st.session_state.cvat_live_data
        frames_by_id = {f.image_id: f for f in live_pkg["frames"]}
        base_queue = live_pkg["queue"]
        gt_map = {}
        cvat_existing_issues = live_pkg.get("issues_by_frame", {})

    al_engine = ActiveLabelCleaningEngine()
    active_budget_pct = float(st.session_state.get("user_budget_pct", 20))
    al_meta: dict = {
        "n_feedback": 0,
        "newly_promoted_to_top20": 0,
        "newly_promoted_to_budget": 0,
        "budget_pct": active_budget_pct,
        "pattern_posteriors": {},
        "elapsed_ms": 0.0,
    }
    if not st.session_state.use_cvat_live_workspace and (
        st.session_state.review_decisions or st.session_state.dismissed_patterns
    ):
        live_queue, al_meta = al_engine.rerank_queue_online(
            base_queue=base_queue,
            feature_df=bundle["feature_df"],
            base_probs=bundle["base_probs"],
            uncertainties=bundle["uncertainties"],
            decisions=st.session_state.review_decisions,
            dismissed_patterns=st.session_state.dismissed_patterns,
            budget_pct=active_budget_pct,
        )
    else:
        live_queue = recompute_queue_with_dismissed_patterns(
            base_queue, st.session_state.dismissed_patterns
        )

    with st.sidebar:
        st.header("🔗 Kết nối Trực tiếp CVAT Server")
        cfg_cvat_url = str(config.get("cvat", {}).get("base_url", "http://localhost:8080")).rstrip("/")
        preset_opts = ["http://localhost:8080", "https://app.cvat.ai", "https://cvat.edufun.ai", "Tùy chỉnh..."]
        preset_idx = preset_opts.index(cfg_cvat_url) if cfg_cvat_url in preset_opts else 3
        preset_url = st.selectbox(
            "Máy chủ CVAT",
            preset_opts,
            index=preset_idx,
        )
        default_url = cfg_cvat_url if preset_url == "Tùy chỉnh..." else preset_url
        cvat_base_url = st.text_input("CVAT Server URL", value=default_url).rstrip("/")

        auth_mode = st.radio("Đăng nhập CVAT", ["Username + Password", "API Token"], horizontal=True)
        cvat_user = ""
        cvat_pass = ""
        cvat_token = ""
        if auth_mode == "API Token":
            cvat_token = st.text_input("Personal Access Token", type="password", key="sb_cvat_tok")
        else:
            cvat_user = st.text_input("Username", key="sb_cvat_usr")
            cvat_pass = st.text_input("Password", type="password", key="sb_cvat_pwd")

        cvat_conn = CVATConnectionConfig(
            base_url=cvat_base_url,
            username=cvat_user,
            password=cvat_pass,
            api_token=cvat_token,
        )

        cvat_task_id = int(st.number_input("Task ID trên CVAT", min_value=1, step=1, key="cvat_task_id"))
        cvat_job_id = int(st.number_input("Job ID trên CVAT", min_value=1, step=1, key="cvat_job_id"))

        if st.button("🔌 Kiểm tra Kết nối & Lấy Tasks CVAT", use_container_width=True):
            try:
                info = test_cvat_connection(cvat_conn)
                st.session_state["cvat_server_tasks"] = info["tasks"]
                st.success(f"Kết nối thành công tới {info['url']} ({len(info['tasks'])} tasks)")
            except Exception as exc:
                st.error(f"Lỗi kết nối CVAT: {exc}")

        if st.session_state.get("cvat_server_tasks"):
            with st.expander("📋 Tasks hiện có trên CVAT", expanded=False):
                for t in st.session_state["cvat_server_tasks"]:
                    st.caption(f"Task **#{t['task_id']}** ({t['size']} ảnh) — `{t['name']}` • Jobs: `{t['job_ids']}`")

        if st.session_state.cvat_live_data is not None:
            st.divider()
            live_meta = st.session_state.cvat_live_data
            st.success(f"Đang giữ dữ liệu thật CVAT Task #{live_meta['task_id']} / Job #{live_meta['job_id']} ({len(live_meta['frames'])} ảnh)")
            st.session_state.use_cvat_live_workspace = st.toggle(
                "🌐 Hiển thị dữ liệu CVAT Live trên Tab 1",
                value=st.session_state.use_cvat_live_workspace,
            )

        xml_sample_path = PROJECT_ROOT / "data" / "sample_cvat_export.xml"
        if xml_sample_path.exists():
            st.download_button(
                "📥 Tải CVAT XML 1.1 mẫu (60 frames)",
                data=xml_sample_path.read_bytes(),
                file_name="m13_real_street_cvat.xml",
                mime="application/xml",
                use_container_width=True,
            )

    for q_item in live_queue:
        q_item.cvat_url = f"{cvat_base_url}/tasks/{int(cvat_task_id)}/jobs/{int(cvat_job_id)}?frame={q_item.cvat_frame}"

    pilot_metrics = summary["comparison"][-1]
    rand_metrics = summary["comparison"][0]
    cur_budget_pct = int(st.session_state.user_budget_pct)
    live_stop_info = compute_smart_stopping_summary(
        live_queue,
        budget_pct=float(cur_budget_pct),
        config=config,
        live_decisions=st.session_state.review_decisions,
    )
    dyn_pilot_rec = _lookup_recall_at_budget(bundle["gain_df"], "SpotlightQC", cur_budget_pct)
    dyn_rand_rec = _lookup_recall_at_budget(bundle["gain_df"], "Random", cur_budget_pct)
    if dyn_pilot_rec is None:
        dyn_pilot_rec = float(live_stop_info["estimated_error_capture_pct"])
    if dyn_rand_rec is None:
        dyn_rand_rec = float(cur_budget_pct)

    # Header & Top KPIs (Dynamically reflect user's chosen K% budget!)
    st.title("🎯 SpotlightQC — Trợ lý Ưu tiên & Khoanh vùng 12 Nhóm Lỗi Nhãn (M13)")
    st.caption(
        "Dữ liệu giao thông xe tự lái BDD100K • Cặp Song Kiếm (YOLO26m-DA + RT-DETR-l + SAHI) • 12 Bộ Bắt Lỗi Nhãn • Chọn linh hoạt Ngân sách Top K% & Active Learning"
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        f"Ngân sách Đang Chọn (Top {cur_budget_pct}%)",
        f"{live_stop_info['frames_to_review']} / {len(live_queue)} ảnh",
        f"Điểm dừng an toàn gợi ý: Top {live_stop_info['recommended_stop_pct']}%",
    )
    kpi2.metric(
        f"Recall Lỗi @ Top {cur_budget_pct}%",
        f"{dyn_pilot_rec:.1f}%",
        f"+{dyn_pilot_rec - dyn_rand_rec:.1f}% so với Random {cur_budget_pct}%",
    )
    kpi3.metric(
        "Safety-Critical Recall (Mốc 20%)",
        f"{pilot_metrics['safety_critical_recall_at_20pct']:.1f}%",
        "Ưu tiên Người đi bộ, Biển báo & Đèn tín hiệu",
    )
    kpi4.metric(
        f"Thời gian Tiết kiệm (ở Top {cur_budget_pct}%)",
        f"{live_stop_info['estimated_time_saved_pct']:.1f}%",
        f"{live_stop_info['spotlight_budget_minutes']:.1f}p thay vì {live_stop_info['baseline_100pct_manual_minutes']:.1f}p",
    )

    tab_work, tab_lead, tab_import, tab_diff, tab_bdd_gt, tab_da_al = st.tabs(
        [
            "🔍 1. Bàn làm việc Reviewer (Spotlight Queue)",
            "📊 2. Dashboard Nhóm trưởng QC & Điểm dừng Thông minh",
            "📥 3. Kiểm duyệt Batch Mới (Upload CVAT XML / BDD100K JSON)",
            "⚡ 4. Demo Thực chiến: Soi Vết Sửa Bài (Pre-label Diff)",
            "🎯 5. Đối chiếu Nhãn Gốc BDD100K (Kiểm chứng Tool)",
            "🧠 6. Domain Adaptation & Active Learning Lab",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: REVIEWER WORKSPACE
    # ------------------------------------------------------------------
    with tab_work:
        col_q, col_canvas, col_reason = st.columns([1.15, 2.25, 1.35], gap="medium")

        with col_q:
            st.subheader("📋 Hàng đợi Ưu tiên & Bộ lọc 12 Lỗi")
            scope_opt = st.selectbox(
                "Chế độ cắt ngân sách kiểm duyệt",
                [
                    "🎚️ Tự chọn Tỷ lệ Ngân sách Top K% (Thực tế)",
                    f"🛑 Dừng tự động tại Điểm dừng An toàn (Top {live_stop_info['recommended_stop_pct']}%)",
                    "🎯 Lọc theo Ngưỡng Điểm Rủi ro (Risk >= X điểm)",
                    "🔴 Chỉ duyệt mức CRITICAL",
                    "📦 Toàn bộ Batch (100%)",
                ],
            )
            if scope_opt.startswith("🎚️"):
                picked_pct = st.slider(
                    "Chọn tỷ lệ % ảnh muốn kiểm duyệt (Top K%)",
                    min_value=1,
                    max_value=100,
                    value=int(st.session_state.user_budget_pct),
                    step=1,
                    help="Tùy thời gian thực tế của đội QC (ví dụ 10% khi gấp rút, 20% tiêu chuẩn, 35-50% cho bản release an toàn cao).",
                )
                if picked_pct != st.session_state.user_budget_pct:
                    st.session_state.user_budget_pct = int(picked_pct)
                    st.rerun()
            elif scope_opt.startswith("🎯"):
                st.session_state.min_risk_cutoff = float(
                    st.slider(
                        "Ngưỡng Điểm Rủi ro tối thiểu (0..95đ)",
                        min_value=0,
                        max_value=95,
                        value=int(st.session_state.min_risk_cutoff),
                        step=5,
                    )
                )

            # Đếm số ca nghi ngờ của đủ 12 Bộ Bắt Lỗi trên toàn hàng đợi
            issue_counts_all: dict[str, int] = {k: 0 for k in ALL_12_DEFECT_DETECTORS}
            for q_it in live_queue:
                seen_types = {r.issue_type for r in q_it.reasons}
                for t_name in seen_types:
                    issue_counts_all[t_name] = issue_counts_all.get(t_name, 0) + 1

            selected_issue_types = st.multiselect(
                "Lọc theo 12 Bộ Bắt Lỗi (Để trống = Lấy tất cả)",
                options=list(ALL_12_DEFECT_DETECTORS.keys()),
                default=[],
                format_func=lambda k: f"{ALL_12_DEFECT_DETECTORS.get(k, k)} ({issue_counts_all.get(k, 0)} ảnh)",
            )

            filtered_q = list(live_queue)
            if scope_opt.startswith("🎚️"):
                k_cut = max(1, int(round(len(filtered_q) * (float(st.session_state.user_budget_pct) / 100.0))))
                filtered_q = filtered_q[:k_cut]
            elif scope_opt.startswith("🛑"):
                filtered_q = filtered_q[: max(1, int(live_stop_info["recommended_stop_rank"]))]
            elif scope_opt.startswith("🎯"):
                filtered_q = [q for q in filtered_q if q.risk_score >= float(st.session_state.min_risk_cutoff)]
            elif scope_opt.startswith("🔴"):
                filtered_q = [q for q in filtered_q if q.priority_tier == "CRITICAL"]

            if selected_issue_types:
                sel_set = set(selected_issue_types)
                filtered_q = [
                    q for q in filtered_q if any(r.issue_type in sel_set for r in q.reasons)
                ]

            with st.expander(f"📊 Thống kê 12 Bộ Bắt Lỗi trong {len(filtered_q)} ảnh đang lọc", expanded=False):
                slice_counts = []
                for det_key, det_desc in ALL_12_DEFECT_DETECTORS.items():
                    cnt_slice = sum(1 for q in filtered_q if any(r.issue_type == det_key for r in q.reasons))
                    slice_counts.append(
                        {"Bộ bắt lỗi": det_key, "Ý nghĩa": det_desc.split(" — ")[-1], "Số ảnh trong lát cắt": cnt_slice, "Toàn Batch": issue_counts_all.get(det_key, 0)}
                    )
                st.dataframe(pd.DataFrame(slice_counts), use_container_width=True, hide_index=True)

            csv_slice_rows = [
                {
                    "rank": q.rank,
                    "image_id": q.image_id,
                    "cvat_frame": q.cvat_frame,
                    "risk_score": q.risk_score,
                    "priority_tier": q.priority_tier,
                    "detected_issue_types": "|".join(sorted({r.issue_type for r in q.reasons})),
                    "top_reason_vi": q.reasons[0].message_vi if q.reasons else "",
                    "cvat_url": q.cvat_url,
                }
                for q in filtered_q
            ]
            st.download_button(
                f"⬇️ Xuất danh sách {len(filtered_q)} ảnh đang chọn (.csv)",
                data=pd.DataFrame(csv_slice_rows).to_csv(index=False).encode("utf-8-sig"),
                file_name=f"spotlightqc_custom_slice_{len(filtered_q)}frames.csv",
                mime="text/csv",
                use_container_width=True,
            )

            if not filtered_q:
                st.warning("Không có frame nào khớp bộ lọc hiện tại.")
                filtered_q = live_queue[:10]

            option_labels = []
            for item in filtered_q:
                status_icon = {
                    "confirmed_bug": "✅",
                    "clean_pass": "⏭️",
                }.get(st.session_state.review_decisions.get(item.image_id, ""), "⬜")
                option_labels.append(
                    f"{status_icon} #{item.rank:03d} | F{item.cvat_frame:03d} | {item.risk_score:.1f}đ ({item.priority_tier})"
                )

            selected_idx = st.radio(
                f"Danh sách ({len(filtered_q)} frames)",
                options=list(range(len(filtered_q))),
                format_func=lambda i: option_labels[i],
                label_visibility="visible",
            )
            selected_item = filtered_q[selected_idx]
            selected_frame = frames_by_id[selected_item.image_id]

            if st.session_state.dismissed_patterns:
                st.info(
                    f"Đang ẩn {len(st.session_state.dismissed_patterns)} mẫu báo giả trên toàn batch."
                )
                if st.button("🔄 Khôi phục mẫu đã ẩn", use_container_width=True):
                    st.session_state.dismissed_patterns = set()
                    st.rerun()

        with col_canvas:
            st.subheader(
                f"🖼️ Frame #{selected_item.cvat_frame} (`{selected_item.image_id}`) — {_tier_badge(selected_item.priority_tier)}"
            )
            t_c1, t_c2, t_c3 = st.columns(3)
            enable_spot = t_c1.checkbox("💡 Bật Soi đèn Spotlight", value=True)
            show_boxes = t_c2.checkbox("📦 Hiện Box người gán", value=True)
            show_gt_audit = t_c3.checkbox("🧪 Hiện đáp án lỗi Benchmark", value=False)

            sa = selected_frame.scene_attrs
            st.caption(
                f"🌤️ Thời tiết: `{sa.weather}` | 🕒 Thời điểm: `{sa.timeofday}` | "
                f"🛣️ Cảnh: `{sa.scene}` | 📦 Số box: `{len(selected_frame.annotations)}` | "
                f"⏱️ Tốc độ gán: `{sa.annotation_time_sec:.1f}s` (`{sa.annotator_id}`)"
            )

            rendered_img = render_spotlight_overlay(
                selected_frame,
                selected_item,
                enable_spotlight=enable_spot,
                show_human_boxes=show_boxes,
            )
            st.image(rendered_img, use_container_width=True)

            if show_gt_audit and selected_item.image_id in gt_map:
                gt_info = gt_map[selected_item.image_id]
                if gt_info["has_error"]:
                    st.error(
                        f"**Đáp án Kiểm thử (Ground Truth):** Ảnh này thực sự chứa **{len(gt_info['injected_errors'])} lỗi**: "
                        + ", ".join(e["type"] for e in gt_info["injected_errors"])
                    )
                else:
                    st.success("**Đáp án Kiểm thử (Ground Truth):** Ảnh sạch không có lỗi chèn.")

        with col_reason:
            st.subheader(f"🧠 Lý do Điểm Rủi ro: `{selected_item.risk_score:.1f}/100`")
            unc_pct = float(selected_item.feature_dict.get("epistemic_uncertainty", 0.15)) * 100.0
            dom_tag = assign_frame_domain(selected_frame.scene_attrs)
            st.caption(f"🌐 Tiểu miền DA: `{dom_tag}` • 📡 Độ bất định Ensemble: `{unc_pct:.1f}%`")
            if al_meta["n_feedback"] > 0:
                promoted_cnt = al_meta.get("newly_promoted_to_budget", al_meta.get("newly_promoted_to_top20", 0))
                st.success(
                    f"⚡ Active Learning đã học từ **{al_meta['n_feedback']}** phản hồi "
                    f"(`{al_meta['elapsed_ms']:.0f}ms`) — kéo **{promoted_cnt}** ca nghi lỗi mới vào Top {cur_budget_pct}%!"
                )
            st.link_button(
                f"🚀 Mở thẳng Frame #{selected_item.cvat_frame} trên CVAT",
                selected_item.cvat_url,
                use_container_width=True,
                type="primary",
            )
            if selected_item.reasons and st.button(
                f"📌 Đẩy {len(selected_item.reasons)} lỗi Frame này lên CVAT Issues",
                key=f"push_frame_iss_{selected_item.cvat_frame}",
                use_container_width=True,
            ):
                try:
                    push_res = push_suspect_issues_to_cvat(
                        cvat_conn,
                        job_id=int(cvat_job_id),
                        queue_items=[selected_item],
                        min_risk_score=0.0,
                    )
                    st.success(
                        f"Đã đẩy {push_res['created_count']} Issue lên CVAT (bỏ qua trùng: {push_res['skipped_duplicate']})."
                    )
                    if push_res["errors"]:
                        st.warning("; ".join(push_res["errors"]))
                except Exception as exc:
                    st.error(f"Không đẩy được lên CVAT (kiểm tra kết nối ở Sidebar): {exc}")

            frame_iss = cvat_existing_issues.get(int(selected_item.cvat_frame), [])
            if frame_iss:
                with st.expander(f"💬 Đang có {len(frame_iss)} Issue trên CVAT cho Frame này", expanded=False):
                    for iss in frame_iss:
                        st.caption(f"Issue #{iss['id']} ({'Đã xử lý' if iss['resolved'] else 'Đang mở'}): {iss['message']}")

            act1, act2 = st.columns(2)
            if act1.button("✅ Xác nhận Lỗi", use_container_width=True):
                st.session_state.review_decisions[selected_item.image_id] = "confirmed_bug"
                st.rerun()
            if act2.button("⏭️ Ảnh ổn (Qua)", use_container_width=True):
                st.session_state.review_decisions[selected_item.image_id] = "clean_pass"
                st.rerun()

            st.divider()
            if not selected_item.reasons:
                st.success("Không phát hiện vùng bất thường cụ thể trên frame này.")
            else:
                for idx_r, rs in enumerate(selected_item.reasons, start=1):
                    with st.container(border=True):
                        sev_vn = _reason_severity_vn(rs.severity)
                        st.markdown(
                            f"**#{idx_r} [{rs.issue_type}]** • {sev_vn} (`{rs.severity}`) *(+{rs.risk_contribution:.1f}đ)*"
                        )
                        st.write(rs.message_vi)
                        if rs.bbox_hint:
                            st.caption(
                                f"📍 Tọa độ gợi ý: `[x1={rs.bbox_hint[0]:.0f}, y1={rs.bbox_hint[1]:.0f}, x2={rs.bbox_hint[2]:.0f}, y2={rs.bbox_hint[3]:.0f}]`"
                            )
                        if st.button(
                            "🚫 Báo giả (Ẩn mẫu này)",
                            key=f"dismiss_{selected_item.image_id}_{idx_r}_{rs.pattern_key}",
                            use_container_width=True,
                        ):
                            st.session_state.dismissed_patterns.add(rs.pattern_key)
                            st.rerun()

        st.divider()
        st.subheader("📑 Bảng Phân loại Lỗi Toàn Batch (Lỗi Nặng / Lỗi Nhẹ / Đạt chuẩn)")
        cls_rows = []
        n_heavy_frames = 0
        n_light_frames = 0
        n_clean_frames = 0
        for q_it in live_queue:
            sev_label, h_cnt, l_cnt = _classify_frame_severity(q_it)
            if sev_label.startswith("🔴"):
                n_heavy_frames += 1
            elif sev_label.startswith("🟡"):
                n_light_frames += 1
            else:
                n_clean_frames += 1
            cls_rows.append(
                {
                    "Hạng": q_it.rank,
                    "Ảnh": q_it.image_id,
                    "Frame CVAT": q_it.cvat_frame,
                    "Phân loại": sev_label,
                    "Điểm Rủi ro": round(q_it.risk_score, 1),
                    "Số lỗi Nặng": h_cnt,
                    "Số lỗi Nhẹ": l_cnt,
                    "Chi tiết lỗi chính": q_it.reasons[0].message_vi if q_it.reasons else "Đạt chuẩn — Không phát hiện lỗi",
                    "Link CVAT": q_it.cvat_url,
                }
            )

        sc_a, sc_b, sc_c = st.columns(3)
        sc_a.metric("🔴 Ảnh Lỗi Nặng (Bắt buộc sửa)", f"{n_heavy_frames} ảnh")
        sc_b.metric("🟡 Ảnh Lỗi Nhẹ (Nên kiểm tra)", f"{n_light_frames} ảnh")
        sc_c.metric("🟢 Ảnh Đạt chuẩn (Cho qua)", f"{n_clean_frames} ảnh")

        sev_filter = st.radio(
            "Lọc Bảng Phân loại:",
            ["Tất cả", "🔴 Lỗi Nặng", "🟡 Lỗi Nhẹ", "🟢 Đạt chuẩn"],
            horizontal=True,
        )
        if sev_filter != "Tất cả":
            cls_rows_show = [r for r in cls_rows if r["Phân loại"] == sev_filter]
        else:
            cls_rows_show = cls_rows

        st.dataframe(
            pd.DataFrame(cls_rows_show),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Link CVAT": st.column_config.LinkColumn("Mở trên CVAT", display_text="🚀 Mở CVAT"),
            },
        )

    # ------------------------------------------------------------------
    # TAB 2: QC LEAD SMART STOPPING & BENCHMARK DASHBOARD
    # ------------------------------------------------------------------
    with tab_lead:
        st.subheader("⏱️ Thanh trượt Ngân sách Thời gian & Điểm dừng An toàn (Smart Stopping)")
        budget_pct = st.slider(
            "Chọn phần trăm hàng đợi dự kiến kiểm duyệt (%)",
            min_value=1,
            max_value=100,
            value=int(st.session_state.user_budget_pct),
            step=1,
        )
        if budget_pct != st.session_state.user_budget_pct:
            st.session_state.user_budget_pct = int(budget_pct)
            st.rerun()
        stop_info = compute_smart_stopping_summary(
            live_queue,
            budget_pct=float(budget_pct),
            config=config,
            live_decisions=st.session_state.review_decisions,
        )

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Số lượng ảnh cần duyệt", f"{stop_info['frames_to_review']} / {stop_info['total_frames']}")
        sc2.metric("Ước tính Lỗi bắt được", f"~{stop_info['estimated_error_capture_pct']}%")
        sc3.metric(
            "Thời gian QC dự kiến",
            f"{stop_info['spotlight_budget_minutes']} phút",
            f"Tiết kiệm {stop_info['estimated_time_saved_pct']}% so với duyệt 100%",
        )
        sc4.metric(
            "Điểm dừng Khuyến nghị Tự động",
            f"Hạng #{stop_info['recommended_stop_rank']} ({stop_info['recommended_stop_pct']}%)",
            "Ngưỡng an toàn < 4% rủi ro dư",
        )

        if stop_info["live_safe_to_stop"]:
            st.success(
                "🟢 **ĐÈN XANH AN TOÀN:** Chuỗi ảnh duyệt gần đây có tỉ lệ lỗi thực tế < 4%. Bạn có thể dừng review sớm và Approve phần còn lại của Batch!"
            )

        ch1, ch2 = st.columns([1.35, 1.0], gap="large")
        with ch1:
            st.markdown("#### 📈 Đường cong Bắt lỗi Tích lũy (Baseline → Pilot)")
            gain_df = bundle["gain_df"]
            fig = px.line(
                gain_df,
                x="reviewed_pct",
                y="captured_error_pct",
                color="method",
                labels={
                    "reviewed_pct": "% Số lượng ảnh được Reviewer kiểm tra",
                    "captured_error_pct": "% Tổng số ảnh lỗi phát hiện được (Error Recall)",
                    "method": "Phương pháp",
                },
            )
            fig.add_vline(
                x=budget_pct,
                line_dash="dash",
                line_color="#ff4b4b",
                annotation_text=f"Ngân sách {budget_pct}%",
            )
            fig.update_layout(height=410, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig, use_container_width=True)

        with ch2:
            st.markdown("#### 🏆 Mức đóng góp của các Tín hiệu (Feature Importance)")
            imp_top = bundle["imp_df"].head(10).iloc[::-1]
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_top["importance_mean"],
                    y=imp_top["feature"],
                    orientation="h",
                )
            )
            fig_imp.update_layout(
                height=410,
                xaxis_title="Độ quan trọng hoán vị (Permutation Importance)",
                yaxis_title="",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown("#### 📋 Bảng So sánh Định lượng Chuẩn M13 (5-Fold Out-of-Fold Evaluation)")
        comp_table = pd.DataFrame(summary["comparison"])[
            [
                "method",
                "error_recall_at_10pct",
                "error_recall_at_20pct",
                "error_recall_at_30pct",
                "safety_critical_recall_at_20pct",
                "precision_at_20pct",
                "review_time_saved_top20_pct",
            ]
        ].rename(
            columns={
                "method": "Phương pháp",
                "error_recall_at_10pct": "Recall@10% (%)",
                "error_recall_at_20pct": "Recall@20% (%)",
                "error_recall_at_30pct": "Recall@30% (%)",
                "safety_critical_recall_at_20pct": "Safety Recall@20% (%)",
                "precision_at_20pct": "Precision@20% (%)",
                "review_time_saved_top20_pct": "Review Time Saved (%)",
            }
        )
        st.dataframe(comp_table, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: LIVE CVAT IMPORT -> PULL JOB -> CCCL AUDIT -> PUSH ISSUES
    # ------------------------------------------------------------------
    with tab_import:
        st.subheader("🌐 Kết nối CVAT Live: Import Ảnh Thật → Bắt Lỗi CCCL → Gắn Issue Thuộc Về CVAT")
        st.info(
            "Luồng dữ liệu thật khép kín với CVAT (cấu hình URL & tài khoản CVAT ở thanh bên trái): "
            "**(1)** Tạo Task & đẩy ảnh `.jpg` + nhãn thật lên CVAT → "
            "**(2)** Kéo frame & nhãn trực tiếp từ CVAT Job về cho model `.pt` + thuật toán CCCL chấm lỗi → "
            "**(3)** Đẩy ngược toàn bộ lỗi bắt được thành **Issues trên CVAT** đúng tọa độ hộp."
        )

        cv1, cv2, cv3 = st.columns([1.4, 1.0, 1.0])
        new_task_name = cv1.text_input("Tên Task mới trên CVAT", value="SpotlightQC_BDD100K_Real")
        n_upload_imgs = cv2.slider("Số ảnh thật đẩy lên CVAT", 3, 50, 10, step=1)
        upload_mode = cv3.selectbox(
            "Nguồn nhãn đi kèm ảnh",
            [
                "Nhãn gốc sạch BDD100K (annotations_clean.json)",
                "Tự sinh Pre-label bằng Model .pt rồi đẩy lên CVAT",
                "Chỉ đẩy ảnh trắng (chưa có nhãn để người gán)",
            ],
        )

        col_up1, col_up2 = st.columns(2)
        if col_up1.button("☁️ 1. Tạo Task & Import Ảnh + Nhãn Thật lên CVAT", use_container_width=True, type="primary"):
            from src.data.bdd100k_parser import parse_bdd100k_json as _parse_bdd

            clean_p = PROJECT_ROOT / "data" / "annotations_clean.json"
            img_dir = PROJECT_ROOT / "data" / "images_subset_2k"
            if not clean_p.exists():
                st.error("Thiếu data/annotations_clean.json.")
            else:
                real_frames = _parse_bdd(clean_p, images_dir=img_dir, max_frames=int(n_upload_imgs))
                with_anns = not upload_mode.startswith("Chỉ đẩy")
                if upload_mode.startswith("Tự sinh"):
                    avail_m = discover_local_models(PROJECT_ROOT / "models")
                    if not avail_m:
                        st.error("Chưa có file `.pt`/`.onnx` trong models/ để sinh Pre-label.")
                        real_frames = []
                    else:
                        from PIL import Image as _PILImage
                        from src.schemas import BBoxAnnotation as _BBox

                        with st.spinner(f"Đang chạy {avail_m[0].name} sinh Pre-label thật cho {len(real_frames)} ảnh..."):
                            for rf in real_frames:
                                with _PILImage.open(rf.image_path) as pim:
                                    preds = predict_image_to_predictions(pim, avail_m[0], conf_thresh=0.30, use_sahi=False, use_tta=True)
                                rf.annotations = [
                                    _BBox(ann_id=i + 1, category=p.category, bbox=list(p.bbox))
                                    for i, p in enumerate(preds)
                                ]
                if real_frames:
                    try:
                        with st.spinner(f"Đang tạo Task '{new_task_name}' & upload {len(real_frames)} ảnh thật lên {cvat_base_url}..."):
                            created = create_cvat_task_with_real_data(
                                cvat_conn,
                                task_name=new_task_name,
                                frames_with_images=real_frames,
                                upload_annotations=with_anns,
                            )
                        st.session_state["cvat_last_created"] = created
                        st.success(
                            f"Đã tạo thành công Task **#{created['task_id']}** / Job **#{created['job_id']}** "
                            f"({created['n_frames']} ảnh thật)! 👉 {created['cvat_url']}"
                        )
                        st.info("Nhập Task ID & Job ID vừa tạo vào thanh Sidebar bên trái rồi bấm **Bước 2** bên dưới để kéo từ CVAT về bắt lỗi.")
                    except Exception as exc:
                        st.error(f"Lỗi khi tạo Task CVAT: {exc}")

        if col_up2.button("📦 Tải Gói ZIP (Ảnh thật + CVAT 1.1 XML) để Import tay", use_container_width=True):
            clean_p = PROJECT_ROOT / "data" / "annotations_clean.json"
            img_dir = PROJECT_ROOT / "data" / "images_subset_2k"
            if clean_p.exists():
                real_frames = parse_bdd100k_json(clean_p, images_dir=img_dir, max_frames=int(n_upload_imgs))
                with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tfz:
                    zip_path = build_cvat_import_zip(real_frames, tfz.name)
                st.download_button(
                    f"⬇️ Tải ngay `{zip_path.name}` ({n_upload_imgs} ảnh + annotations.xml)",
                    data=zip_path.read_bytes(),
                    file_name=f"cvat_real_bdd100k_{n_upload_imgs}imgs.zip",
                    mime="application/zip",
                )

        st.markdown("---")
        avail_models_cvat = discover_local_models(PROJECT_ROOT / "models")
        pm_options = [p.name for p in avail_models_cvat] + ["Dùng CCCL-WBF Parquet có sẵn (nếu tên ảnh thuộc BDD100K 2k)"]
        pc1, pc2 = st.columns([1.8, 1.0])
        cvat_detector_choice = pc1.selectbox("Model dùng để bắt lỗi trên Job CVAT", pm_options, key="cvat_det_choice")
        cvat_use_tta = pc2.checkbox("Dùng Flip-TTA Đồng thuận (cho model .pt/.onnx)", value=True, key="cvat_tta_chk")

        if st.button(f"⬇️ 2. Kéo Dữ liệu Thật từ CVAT (Task #{cvat_task_id} / Job #{cvat_job_id}) & Chạy CCCL Bắt Lỗi", use_container_width=True):
            try:
                with st.spinner(f"Đang kéo ảnh & nhãn thật từ CVAT Job #{cvat_job_id}..."):
                    cvat_frames, raw_issues = pull_cvat_job_as_frames(
                        cvat_conn,
                        task_id=int(cvat_task_id),
                        job_id=int(cvat_job_id),
                        local_images_dir=PROJECT_ROOT / "data" / "images_subset_2k",
                        download_missing_images=True,
                    )
                chosen_model_path = next((p for p in avail_models_cvat if p.name == cvat_detector_choice), None)
                with st.spinner(f"Đang chạy CCCL bắt lỗi trên {len(cvat_frames)} ảnh thật từ CVAT..."):
                    audited_fs, cvat_queue, cvat_fdf, cvat_rmap = audit_cvat_frames_and_build_queue(
                        cvat_frames,
                        config=config,
                        task_id=int(cvat_task_id),
                        job_id=int(cvat_job_id),
                        base_url=cvat_base_url,
                        model_path=chosen_model_path,
                        predictions_parquet=PROJECT_ROOT / "data" / "model_predictions.parquet",
                        use_tta=bool(cvat_use_tta),
                    )
                iss_by_f: dict[int, list[dict]] = {}
                for iss in raw_issues:
                    iss_by_f.setdefault(int(iss["frame"]), []).append(iss)
                st.session_state.cvat_live_data = {
                    "task_id": int(cvat_task_id),
                    "job_id": int(cvat_job_id),
                    "frames": audited_fs,
                    "queue": cvat_queue,
                    "issues_by_frame": iss_by_f,
                }
                st.session_state.use_cvat_live_workspace = True
                st.success(
                    f"Đã đồng bộ **{len(audited_fs)} ảnh thật** từ CVAT Job #{cvat_job_id} "
                    f"(phát hiện {sum(len(q.reasons) for q in cvat_queue)} vùng nghi ngờ)! Tab 1 đã tự chuyển sang dữ liệu CVAT này."
                )
            except Exception as exc:
                st.error(f"Lỗi khi kéo & phân tích Job CVAT: {exc}")

        if st.session_state.cvat_live_data is not None:
            cv_pkg = st.session_state.cvat_live_data
            cv_q = cv_pkg["queue"]
            pc_push1, pc_push2 = st.columns([1.0, 1.5])
            min_push_risk = pc_push1.slider("Ngưỡng điểm rủi ro tối thiểu để gắn Issue CVAT", 0.0, 80.0, 20.0, 5.0)
            if pc_push2.button(
                f"📌 3. Đẩy Toàn Bộ Lỗi Đã Bắt Thành Issues Thuộc Về CVAT Job #{cv_pkg['job_id']}",
                use_container_width=True,
                type="primary",
            ):
                try:
                    with st.spinner("Đang tạo Issues kèm tọa độ hộp trực tiếp trên CVAT..."):
                        p_res = push_suspect_issues_to_cvat(
                            cvat_conn,
                            job_id=int(cv_pkg["job_id"]),
                            queue_items=cv_q,
                            min_risk_score=float(min_push_risk),
                        )
                    st.success(
                        f"Hoàn tất! Đã tạo **{p_res['created_count']} Issues mới** trực tiếp trên CVAT Job #{cv_pkg['job_id']} "
                        f"(bỏ qua trùng: {p_res['skipped_duplicate']}). Mở CVAT sẽ thấy ghim lỗi nằm đúng lên box!"
                    )
                    if p_res["errors"]:
                        st.warning("; ".join(p_res["errors"][:5]))
                except Exception as exc:
                    st.error(f"Lỗi đẩy Issues lên CVAT: {exc}")

            cv_rows = [
                {
                    "Hạng": q.rank,
                    "CVAT Frame": q.cvat_frame,
                    "Ảnh": q.image_id,
                    "Điểm Rủi ro": q.risk_score,
                    "Số lỗi CCCL": len(q.reasons),
                    "Cảnh báo chính": q.reasons[0].message_vi if q.reasons else "Ổn định",
                    "Mở trên CVAT": q.cvat_url,
                }
                for q in cv_q
            ]
            st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📥 Kiểm duyệt Ngoại tuyến từ File Xuất CVAT XML / BDD100K JSON")
        st.write(
            "Dùng khi bạn không kết nối trực tiếp API: tải file XML/JSON đã xuất từ CVAT vào đây để nhận Hàng đợi Ưu tiên + Deep-Link."
        )
        ic1, ic2 = st.columns(2)
        cvat_task_input = ic1.number_input("CVAT Task ID", min_value=1, value=int(cvat_task_id))
        cvat_job_input = ic2.number_input("CVAT Job ID", min_value=1, value=int(cvat_job_id))

        uploaded = st.file_uploader(
            "Chọn file `.xml` (CVAT 1.1) hoặc `.json` (BDD100K)",
            type=["xml", "json"],
        )
        use_sample_xml = st.button("🧪 Dùng thử ngay file `data/sample_cvat_export.xml` (60 frames)")

        imported_frames = None
        if use_sample_xml:
            imported_frames = parse_cvat_xml(PROJECT_ROOT / "data" / "sample_cvat_export.xml")
        elif uploaded is not None:
            suffix = Path(uploaded.name).suffix.lower()
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            if suffix == ".xml":
                imported_frames = parse_cvat_xml(tmp_path)
            else:
                imported_frames = parse_bdd100k_json(tmp_path)

        if imported_frames:
            cfg_custom = json.loads(json.dumps(config))
            cfg_custom["cvat"]["default_task_id"] = int(cvat_task_input)
            cfg_custom["cvat"]["default_job_id"] = int(cvat_job_input)

            f_df, r_map = extract_batch_signals(imported_frames, cfg_custom)
            ranker = SpotlightQCMetaRanker.load(PROJECT_ROOT / "outputs" / "ranker_model.joblib")
            imp_probs = ranker.predict_scores(f_df)
            imp_queue = build_ranked_review_queue(
                imported_frames, f_df, r_map, imp_probs, cfg_custom
            )

            st.success(f"Đã chấm điểm và xếp hạng thành công **{len(imp_queue)} frames**!")
            out_rows = [
                {
                    "Hạng": q.rank,
                    "Frame CVAT": q.cvat_frame,
                    "Ảnh": q.image_id,
                    "Điểm Rủi ro": q.risk_score,
                    "Mức Ưu tiên": q.priority_tier,
                    "Lý do hàng đầu": q.reasons[0].message_vi if q.reasons else "Ổn định",
                    "CVAT Deep-Link": q.cvat_url,
                }
                for q in imp_queue
            ]
            st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)

            st.download_button(
                "⬇️ Tải xuống Ranked Review Queue (.json)",
                data=json.dumps([q.to_dict() for q in imp_queue], ensure_ascii=False, indent=2),
                file_name="spotlightqc_ranked_queue.json",
                mime="application/json",
            )

    # ------------------------------------------------------------------
    # TAB 4: REAL-WORLD CASE STUDY (PRE-LABEL VS HUMAN EDIT DIFF)
    # ------------------------------------------------------------------
    with tab_diff:
        st.subheader("⚡ Thử nghiệm Thực tế: Bắt lỗi KHÔNG CẦN chạy model đè Pre-label")
        st.info(
            "Giả sử công ty đã dùng **model Pre-label xịn nhất** vẽ sẵn nháp lên ảnh đường phố thật, sau đó Annotator vào sửa trên CVAT. "
            "M13 dùng **Prelabel-vs-Human Diff + Luật Hình học** để bắt những lỗi mà chính model Pre-label không tự biết."
        )

        clean_json_path = PROJECT_ROOT / "data" / "annotations_clean.json"
        if clean_json_path.exists():
            # Read lightweight label slice without re-scanning all 2,000 JPG optical stats on UI boot
            clean_frames_sample = parse_bdd100k_json(clean_json_path, max_frames=120)
            crowded_frame = max(clean_frames_sample, key=lambda f: len(f.annotations))
            cand_img = PROJECT_ROOT / "data" / "images_subset_2k" / crowded_frame.image_id
            if cand_img.exists():
                crowded_frame.image_path = str(cand_img)
            import copy
            from src.schemas import ModelPrediction, RankedFrameResult

            prelabel_snap = [
                ModelPrediction(
                    pred_id=a.ann_id,
                    category=a.category,
                    bbox=list(a.bbox),
                    confidence=0.92 if i % 2 == 0 else 0.86,
                    source="full",
                )
                for i, a in enumerate(crowded_frame.annotations)
            ]

            case_opt = st.radio(
                "Chọn tình huống thực tế của Annotator trên ảnh đường phố đông đúc:",
                [
                    "Ca 1: Annotator lỡ tay XÓA NHẦM 1 box Pre-label + Quên bật Occluded",
                    "Ca 2: Annotator sửa nhầm Class (xe tải/ô tô -> người đi bộ)",
                    "Ca 3: Annotator LƯỜI (0% chỉnh sửa bản nháp, bấm Submit trong 3.5 giây)",
                ],
            )

            sub_frame = copy.deepcopy(crowded_frame)
            if case_opt.startswith("Ca 1"):
                sub_frame.scene_attrs.annotation_time_sec = 22.0
                victim = next(
                    (a for a in sub_frame.annotations if a.category in {"pedestrian", "car"}),
                    sub_frame.annotations[0],
                )
                sub_frame.annotations = [a for a in sub_frame.annotations if a.ann_id != victim.ann_id]
                for a in sub_frame.annotations:
                    if a.occluded:
                        a.occluded = False
                        break
            elif case_opt.startswith("Ca 2"):
                sub_frame.scene_attrs.annotation_time_sec = 18.0
                target_box = next(
                    (a for a in sub_frame.annotations if a.category in {"car", "truck", "bus"}),
                    sub_frame.annotations[0],
                )
                target_box.category = "pedestrian"
            else:
                sub_frame.scene_attrs.annotation_time_sec = 3.5

            diff_feats, diff_reasons = evaluate_prelabel_human_diff(prelabel_snap, sub_frame)
            _, geom_reasons = evaluate_geometry_and_attribute_rules(sub_frame, config)
            combined_reasons = diff_reasons + geom_reasons

            dc1, dc2 = st.columns([1.6, 1.2])
            with dc1:
                fake_res = RankedFrameResult(
                    rank=1,
                    image_id=sub_frame.image_id,
                    cvat_frame=sub_frame.cvat_frame,
                    risk_score=min(100.0, sum(r.risk_contribution for r in combined_reasons)),
                    raw_prob=0.95,
                    priority_tier="CRITICAL",
                    estimated_manual_sec=25.0,
                    estimated_spotlight_sec=8.0,
                    cvat_url=f"{cvat_base_url}/tasks/{int(cvat_task_id)}/jobs/{int(cvat_job_id)}?frame={sub_frame.cvat_frame}",
                    reasons=combined_reasons,
                )
                st.image(
                    render_spotlight_overlay(sub_frame, fake_res, enable_spotlight=True, show_human_boxes=True),
                    use_container_width=True,
                    caption=f"Ảnh thật: {sub_frame.image_id} ({len(crowded_frame.annotations)} vật thể) — Thời gian xử lý Diff: < 5ms (0đ GPU)",
                )
            with dc2:
                st.metric("Tổng số lỗi M13 bắt được", f"{len(combined_reasons)} lỗi")
                st.metric("Tỉ lệ giữ nguyên bản nháp", f"{diff_feats['diff_unchanged_ratio']*100:.0f}%")
                for r in combined_reasons:
                    st.markdown(f"- **[{r.issue_type} | {_reason_severity_vn(r.severity)}]** {r.message_vi}")
        else:
            st.warning("Chưa có dữ liệu annotations_clean.json.")

    # Live Local AI Inference + CCCL Audit Panel inside Tab 3
    with tab_import:
        st.divider()
        st.subheader("🚀 Chạy Trực Tiếp Model Đã Fine-Tune (`.pt` / `.onnx`) + Thuật Toán CCCL Bắt Lỗi")
        avail_models = discover_local_models(PROJECT_ROOT / "models")
        if not avail_models:
            st.info("Chưa có file `.pt` hoặc `.onnx` trong thư mục `models/`. Đặt weights vào `models/` để chạy trực tiếp.")
        else:
            mc1, mc2, mc3, mc4 = st.columns([2, 1, 1, 1])
            sel_model = mc1.selectbox(
                "Chọn model đã fine-tune",
                avail_models,
                format_func=lambda p: f"{p.name} ({p.stat().st_size / 1e6:.1f} MB)",
            )
            conf_val = mc2.slider("Ngưỡng tự tin", 0.15, 0.70, 0.30, 0.05)
            use_tta_live = mc3.checkbox("Flip-TTA Đồng thuận (CCCL)", value=True)
            use_sahi_live = mc4.checkbox("Bật SAHI 2x2", value=False)

            live_mode = st.radio(
                "Chọn chế độ chạy thử thực tế:",
                [
                    "Chế độ A: Thử nghiệm Bắt lỗi Nhãn bằng CCCL trên ảnh BDD100K thật (Có sẵn nhãn lỗi + Ground Truth đối chiếu)",
                    "Chế độ B: Tải ảnh mới bất kỳ (.jpg/.png) + file nhãn tùy chọn (.json/.xml)",
                ],
                key="live_cccl_mode",
            )

            if live_mode.startswith("Chế độ A"):
                err_frames = [
                    f
                    for f in frames_by_id.values()
                    if gt_map.get(f.image_id, {}).get("has_error")
                    and f.image_path
                    and Path(f.image_path).exists()
                ][:50]
                if not err_frames:
                    st.warning("Không tìm thấy ảnh BDD100K có lỗi trên ổ đĩa.")
                else:
                    sel_err_id = st.selectbox(
                        "Chọn ảnh BDD100K có lỗi gán nhãn thực tế để chạy kiểm chứng",
                        [f.image_id for f in err_frames],
                        format_func=lambda iid: (
                            f"{iid} — {len(gt_map[iid].get('injected_errors', []))} lỗi thật "
                            f"({', '.join(sorted({e.get('type', '?') for e in gt_map[iid].get('injected_errors', [])}))})"
                        ),
                    )
                    if st.button("🔍 Chạy Model `.pt` + Thuật toán CCCL Bắt Lỗi", key="run_live_cccl_btn"):
                        from PIL import Image

                        target_f = next(f for f in err_frames if f.image_id == sel_err_id)
                        pil_err = Image.open(target_f.image_path).convert("RGB")
                        with st.spinner(f"Đang chạy {sel_model.name} (TTA={use_tta_live}, SAHI={use_sahi_live}) + CCCL..."):
                            audited_frame, res_cccl, opt_stats = audit_single_image_with_cccl(
                                target_f.image_id,
                                pil_err,
                                sel_model,
                                annotations=target_f.annotations,
                                conf_thresh=float(conf_val),
                                use_sahi=bool(use_sahi_live),
                                use_tta=bool(use_tta_live),
                                config=config,
                            )
                            audited_frame.image_path = target_f.image_path
                            overlay_im = render_spotlight_overlay(audited_frame, res_cccl, enable_spotlight=True, show_human_boxes=True)

                        ac1, ac2 = st.columns([1.5, 1.1])
                        with ac1:
                            st.image(
                                overlay_im,
                                use_container_width=True,
                                caption=f"SpotlightQC + CCCL ({sel_model.name}) | Risk Score: {res_cccl.risk_score:.1f}/100",
                            )
                        with ac2:
                            st.metric("Điểm Rủi ro CCCL", f"{res_cccl.risk_score:.1f} / 100 ({res_cccl.priority_tier})")
                            st.metric("Số vùng nghi ngờ phát hiện", len(res_cccl.reasons))
                            st.markdown("**Lỗi do CCCL phát hiện trực tiếp:**")
                            for r in res_cccl.reasons[:8]:
                                st.markdown(f"- **[{r.issue_type}]** {r.message_vi}")
                            st.markdown("**Đối chiếu Ground Truth thật (`ground_truth_errors.json`):**")
                            for gt_e in gt_map[sel_err_id].get("injected_errors", []):
                                st.write(f"- ✅ `{gt_e.get('type')}`: `{gt_e}`")
            else:
                up_col1, up_col2 = st.columns(2)
                live_img_file = up_col1.file_uploader(
                    "Tải lên ảnh giao thông bất kỳ (`.jpg`, `.png`)",
                    type=["jpg", "jpeg", "png"],
                    key="live_img_upload",
                )
                live_lbl_file = up_col2.file_uploader(
                    "Tùy chọn: Tải kèm file nhãn cần kiểm lỗi (`.json` BDD100K hoặc `.xml` CVAT)",
                    type=["json", "xml"],
                    key="live_lbl_upload",
                )
                if live_img_file is not None:
                    from PIL import Image, ImageDraw

                    pil_live = Image.open(live_img_file).convert("RGB")
                    custom_anns = None
                    if live_lbl_file is not None:
                        suf = Path(live_lbl_file.name).suffix.lower()
                        with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as tfh:
                            tfh.write(live_lbl_file.getvalue())
                            lbl_tmp = Path(tfh.name)
                        parsed_lbl_frames = parse_cvat_xml(lbl_tmp) if suf == ".xml" else parse_bdd100k_json(lbl_tmp)
                        matched_lbl = next((pf for pf in parsed_lbl_frames if pf.image_id == live_img_file.name), None)
                        if matched_lbl is None and parsed_lbl_frames:
                            matched_lbl = parsed_lbl_frames[0]
                        if matched_lbl is not None:
                            custom_anns = matched_lbl.annotations

                    with st.spinner(f"Đang chạy {sel_model.name}..."):
                        live_frame, res_live, opt_stats = audit_single_image_with_cccl(
                            live_img_file.name,
                            pil_live,
                            sel_model,
                            annotations=custom_anns,
                            conf_thresh=float(conf_val),
                            use_sahi=bool(use_sahi_live),
                            use_tta=bool(use_tta_live),
                            config=config,
                        )
                        live_preds = live_frame.predictions

                    lc1, lc2 = st.columns([1.6, 1.1])
                    with lc1:
                        if custom_anns is not None:
                            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as im_tmp:
                                pil_live.save(im_tmp.name)
                                live_frame.image_path = im_tmp.name
                            vis = render_spotlight_overlay(live_frame, res_live, enable_spotlight=True, show_human_boxes=True)
                            st.image(vis, use_container_width=True, caption=f"CCCL Audit: {live_img_file.name} | Risk={res_live.risk_score:.1f}/100")
                        else:
                            vis = pil_live.copy()
                            draw = ImageDraw.Draw(vis)
                            for pr in live_preds:
                                draw.rectangle(pr.bbox, outline=(0, 220, 120), width=2)
                                draw.text((pr.bbox[0] + 2, max(0, pr.bbox[1] - 12)), f"{pr.category} {pr.confidence:.2f}", fill=(0, 255, 140))
                            st.image(vis, use_container_width=True, caption=f"{live_img_file.name} — Phát hiện {len(live_preds)} vật thể (đã khử trùng lặp)")
                    with lc2:
                        st.metric("Số vật thể AI phát hiện", len(live_preds))
                        st.metric("Độ sáng / Chói", f"{opt_stats['brightness']:.0f} | {opt_stats['glare_ratio']*100:.1f}%")
                        if custom_anns is not None:
                            st.metric("Điểm Rủi ro CCCL", f"{res_live.risk_score:.1f} / 100")
                        if live_preds:
                            st.write("**Phân bố lớp:**", dict(pd.Series([p.category for p in live_preds]).value_counts()))
                        if res_live.reasons:
                            st.warning(f"Phát hiện {len(res_live.reasons)} cảnh báo:")
                            for gr in res_live.reasons[:8]:
                                st.write(f"- **[{gr.issue_type}]** {gr.message_vi}")

    # ------------------------------------------------------------------
    # TAB 5: BDD100K ORIGINAL GROUND-TRUTH VS TOOL AUDIT
    # ------------------------------------------------------------------
    with tab_bdd_gt:
        st.subheader("🎯 Đối chiếu trực tiếp với Bộ Dữ liệu Gốc BDD100K & CVAT Job 31")
        st.caption(
            "So sánh song song nhãn gốc sạch BDD100K (`annotations_clean.json`) + lỗi thật (`ground_truth_errors.json`) "
            "với kết quả mà tool SpotlightQC/CCCL bắt được để tự kiểm chứng ĐÚNG (TP) / BÁO NHẦM (FP) / BỎ SÓT (FN)."
        )

        @st.cache_data(show_spinner=False)
        def _load_bdd_gt_lookup() -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], list[str]]:
            clean_path = PROJECT_ROOT / "data" / "annotations_clean.json"
            noisy_path = PROJECT_ROOT / "data" / "annotations_noisy_eval.json"
            gt_err_path = PROJECT_ROOT / "data" / "ground_truth_errors.json"
            clean_by_id: dict[str, list[dict[str, Any]]] = {}
            gt_by_id: dict[str, list[dict[str, Any]]] = {}
            ordered_ids: list[str] = []
            if clean_path.exists():
                for rec in json.loads(clean_path.read_text(encoding="utf-8")):
                    clean_by_id[str(rec["name"])] = rec.get("labels", [])
            if noisy_path.exists():
                for rec in json.loads(noisy_path.read_text(encoding="utf-8")):
                    ordered_ids.append(str(rec["name"]))
            if gt_err_path.exists():
                for rec in json.loads(gt_err_path.read_text(encoding="utf-8")):
                    gt_by_id[str(rec["image_id"])] = rec.get("injected_errors", [])
            return clean_by_id, gt_by_id, ordered_ids

        clean_by_id, gt_by_id, ordered_ids = _load_bdd_gt_lookup()
        queue_by_id = {q.image_id: q for q in live_queue}
        cvat_100_idx = {img_id: idx for idx, img_id in enumerate(ordered_ids[:100])}

        # Support direct URL deep-link: http://localhost:8501/?frame=52
        qp_frame = st.query_params.get("frame")
        if qp_frame is not None and "bdd_gt_qp_applied" not in st.session_state:
            try:
                qp_idx = int(qp_frame)
                if 0 <= qp_idx < len(ordered_ids) and ordered_ids[qp_idx] in queue_by_id:
                    st.session_state["bdd_gt_select_img"] = ordered_ids[qp_idx]
                    st.session_state["bdd_gt_qp_applied"] = qp_frame
            except Exception:
                pass

        f_col1, f_col_sort, f_col2 = st.columns([1.2, 1.3, 1.9])
        with f_col1:
            gt_scope = st.selectbox(
                "Phạm vi ảnh BDD100K:",
                [
                    "100 ảnh đang nạp trên CVAT (Task 34 / Job 31)",
                    "Tất cả 2.000 ảnh BDD100K",
                    "Chỉ ảnh có lỗi thật trong GT (471 ảnh)",
                    "Chỉ ảnh sạch gốc BDD100K (1.529 ảnh)",
                ],
                key="bdd_gt_scope",
            )
        with f_col_sort:
            gt_sort = st.selectbox(
                "Sắp xếp theo:",
                [
                    "🔥 Tự tin cao nhất & bắt đúng nhất",
                    "📈 Điểm rủi ro (Risk Score) cao nhất",
                    "🔢 Thứ tự Frame gốc",
                ],
                key="bdd_gt_sort",
            )

        if gt_scope.startswith("100 ảnh"):
            cand_ids = [iid for iid in ordered_ids[:100] if iid in queue_by_id]
        elif gt_scope.startswith("Chỉ ảnh có lỗi"):
            cand_ids = [iid for iid in ordered_ids if gt_by_id.get(iid) and iid in queue_by_id]
        elif gt_scope.startswith("Chỉ ảnh sạch"):
            cand_ids = [iid for iid in ordered_ids if not gt_by_id.get(iid) and iid in queue_by_id]
        else:
            cand_ids = [iid for iid in ordered_ids if iid in queue_by_id]

        from src.signals.geometry_rules import compute_iou as _gt_iou

        def _score_cand(iid: str) -> tuple[int, int, float]:
            q_i = queue_by_id[iid]
            gts = gt_by_id.get(iid, [])
            m_gt: set[int] = set()
            tp_c = 0
            for reg in q_i.reasons:
                for gi, g in enumerate(gts):
                    if gi in m_gt or g.get("type") != reg.issue_type:
                        continue
                    gid = g.get("ann_id") or g.get("annotation_id")
                    if reg.annotation_id is not None and gid is not None and int(reg.annotation_id) == int(gid):
                        m_gt.add(gi)
                        tp_c += 1
                        break
                    gb = g.get("bbox")
                    if reg.bbox_hint is not None and gb is not None and _gt_iou(reg.bbox_hint, gb) >= 0.30:
                        m_gt.add(gi)
                        tp_c += 1
                        break
            fp_c = len(q_i.reasons) - tp_c
            return tp_c, fp_c, float(q_i.risk_score)

        cand_stats = {iid: _score_cand(iid) for iid in cand_ids}
        if gt_sort.startswith("🔥"):
            cand_ids = sorted(
                cand_ids,
                key=lambda iid: (
                    cand_stats[iid][0] > 0 and cand_stats[iid][1] == 0,
                    cand_stats[iid][0],
                    cand_stats[iid][0] / max(1, cand_stats[iid][0] + cand_stats[iid][1]),
                    cand_stats[iid][2],
                ),
                reverse=True,
            )
        elif gt_sort.startswith("📈"):
            cand_ids = sorted(cand_ids, key=lambda iid: cand_stats[iid][2], reverse=True)

        # Quick navigation bar: Jump by CVAT Frame #, Prev/Next, Next GT Error
        if cand_ids:
            cur_sel = st.session_state.get("bdd_gt_select_img")
            if cur_sel not in cand_ids:
                cur_sel = cand_ids[0]
                st.session_state["bdd_gt_select_img"] = cur_sel
            cur_pos = cand_ids.index(cur_sel)

            nav1, nav2, nav3, nav4, nav5 = st.columns([0.85, 0.85, 1.25, 1.1, 1.25])
            with nav1:
                if st.button("⬅️ Ảnh trước", use_container_width=True, key="gt_prev_btn"):
                    st.session_state["bdd_gt_select_img"] = cand_ids[(cur_pos - 1) % len(cand_ids)]
                    st.rerun()
            with nav2:
                if st.button("Ảnh sau ➡️", use_container_width=True, key="gt_next_btn"):
                    st.session_state["bdd_gt_select_img"] = cand_ids[(cur_pos + 1) % len(cand_ids)]
                    st.rerun()
            with nav3:
                jump_num = st.number_input(
                    "Gõ số Frame CVAT (0-99):",
                    min_value=0,
                    max_value=max(0, min(99, len(ordered_ids) - 1)),
                    value=int(cvat_100_idx.get(cur_sel, 0)),
                    step=1,
                    key="gt_jump_frame_num",
                )
            with nav4:
                if st.button("🚀 Nhảy tới Frame", use_container_width=True, key="gt_jump_btn"):
                    target_iid = ordered_ids[int(jump_num)]
                    if target_iid in queue_by_id:
                        if target_iid not in cand_ids:
                            st.session_state["bdd_gt_scope"] = "100 ảnh đang nạp trên CVAT (Task 34 / Job 31)"
                        st.session_state["bdd_gt_select_img"] = target_iid
                        st.rerun()
            with nav5:
                if st.button("🎯 Lỗi thật tiếp theo", use_container_width=True, key="gt_next_err_btn"):
                    for offset in range(1, len(cand_ids) + 1):
                        nxt_iid = cand_ids[(cur_pos + offset) % len(cand_ids)]
                        if gt_by_id.get(nxt_iid):
                            st.session_state["bdd_gt_select_img"] = nxt_iid
                            st.rerun()
                            break

        with f_col2:
            sel_img_id = st.selectbox(
                f"Chọn ảnh để đối chiếu ({len(cand_ids)} ảnh):",
                cand_ids,
                format_func=lambda iid: (
                    f"{'[CVAT #' + str(cvat_100_idx[iid]) + '] ' if iid in cvat_100_idx else ''}"
                    f"{iid} | Risk:{cand_stats[iid][2]:.0f} | Đúng:{cand_stats[iid][0]} Nhầm:{cand_stats[iid][1]}"
                ),
                key="bdd_gt_select_img",
            )

        if sel_img_id and sel_img_id in queue_by_id:
            q_item = queue_by_id[sel_img_id]
            fr_obj = frames_by_id.get(sel_img_id)
            gt_errs_here = gt_by_id.get(sel_img_id, [])
            clean_lbls = clean_by_id.get(sel_img_id, [])

            # Match tool alerts vs GT injected_errors using the same IoU >= 0.30 / ann_id rule
            from src.signals.geometry_rules import compute_iou as _gt_iou

            matched_gt_idx: set[int] = set()
            tool_verdicts: list[tuple[Any, str]] = []
            for reg in q_item.reasons:
                hit_idx = -1
                for gi, g in enumerate(gt_errs_here):
                    if gi in matched_gt_idx or g.get("type") != reg.issue_type:
                        continue
                    gid = g.get("ann_id") or g.get("annotation_id")
                    if reg.annotation_id is not None and gid is not None and int(reg.annotation_id) == int(gid):
                        hit_idx = gi
                        break
                    gb = g.get("bbox")
                    if reg.bbox_hint is not None and gb is not None and _gt_iou(reg.bbox_hint, gb) >= 0.30:
                        hit_idx = gi
                        break
                if hit_idx >= 0:
                    matched_gt_idx.add(hit_idx)
                    tool_verdicts.append((reg, "✅ ĐÚNG (TP)"))
                else:
                    tool_verdicts.append((reg, "⚠️ BÁO NHẦM (FP)"))

            missed_gts = [g for gi, g in enumerate(gt_errs_here) if gi not in matched_gt_idx]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Box gốc sạch BDD100K", len(clean_lbls))
            m2.metric("Lỗi thật (Ground Truth)", len(gt_errs_here))
            m3.metric("Tool bắt đúng (TP)", len(matched_gt_idx))
            m4.metric("Báo nhầm (FP) / Sót (FN)", f"{len(q_item.reasons) - len(matched_gt_idx)} / {len(missed_gts)}")

            if sel_img_id in cvat_100_idx:
                c_idx = cvat_100_idx[sel_img_id]
                cvat_base = config.get("cvat", {}).get("base_url", "http://localhost:8080").rstrip("/")
                st.markdown(
                    f"🔗 **Link mở thẳng ảnh này trên CVAT (Task 34 / Job 31, Frame #{c_idx}):** "
                    f"[{cvat_base}/tasks/34/jobs/31?frame={c_idx}]({cvat_base}/tasks/34/jobs/31?frame={c_idx})"
                )

            img_disk_path = PROJECT_ROOT / "data" / "images_subset_2k" / sel_img_id
            if img_disk_path.exists():
                from PIL import Image as _PilImage, ImageDraw as _PilDraw

                view_mode = st.radio(
                    "Chế độ soi ảnh:",
                    [
                        "So sánh 3 lớp (Nhãn gốc BDD100K | Phần đánh sai GT | Tool nhận diện)",
                        "Chỉ xem Nhãn gốc sạch BDD100K (Phóng to)",
                        "Chỉ xem Phần bị đánh sai / Lỗi thật (Phóng to)",
                        "Chỉ xem Tool nhận diện TP/FP/FN (Phóng to)",
                    ],
                    horizontal=True,
                    key="bdd_gt_view_mode",
                )

                with _PilImage.open(img_disk_path) as im_base:
                    im_clean_vis = im_base.convert("RGB")
                d_clean = _PilDraw.Draw(im_clean_vis)
                for lbl in clean_lbls:
                    b2 = lbl.get("box2d") or {}
                    if b2:
                        coords = [float(b2["x1"]), float(b2["y1"]), float(b2["x2"]), float(b2["y2"])]
                        d_clean.rectangle(coords, outline=(0, 212, 255), width=2)
                        d_clean.text((coords[0] + 2, max(0.0, coords[1] - 12.0)), str(lbl.get("category", "")), fill=(0, 230, 255))

                with _PilImage.open(img_disk_path) as im_base_err:
                    im_err_vis = im_base_err.convert("RGB")
                d_err = _PilDraw.Draw(im_err_vis)
                if fr_obj is not None:
                    for a in fr_obj.annotations:
                        d_err.rectangle(a.bbox, outline=(180, 190, 205), width=1)
                for g in gt_errs_here:
                    gb = g.get("bbox")
                    if gb:
                        d_err.rectangle(gb, outline=(255, 45, 95), width=4)
                        cat_txt = g.get("category", "")
                        d_err.text((gb[0] + 2, max(0.0, gb[1] - 13.0)), f"SAI THẬT: {g.get('type')} ({cat_txt})", fill=(255, 70, 110))

                with _PilImage.open(img_disk_path) as im_base2:
                    im_tl = im_base2.convert("RGB")
                d_tl = _PilDraw.Draw(im_tl)
                if fr_obj is not None:
                    for a in fr_obj.annotations:
                        d_tl.rectangle(a.bbox, outline=(160, 175, 190), width=1)
                for reg, verdict in tool_verdicts:
                    if reg.bbox_hint:
                        col_rgb = (40, 220, 110) if verdict.startswith("✅") else (255, 175, 25)
                        d_tl.rectangle(reg.bbox_hint, outline=col_rgb, width=4)
                        d_tl.text((reg.bbox_hint[0] + 2, max(0.0, reg.bbox_hint[1] - 13.0)), f"{verdict[:2]} {reg.issue_type}", fill=col_rgb)
                for mg in missed_gts:
                    gb = mg.get("bbox")
                    if gb:
                        d_tl.rectangle(gb, outline=(255, 45, 45), width=3)
                        d_tl.text((gb[0] + 2, min(im_tl.height - 14.0, gb[3] + 2.0)), f"SÓT (FN): {mg.get('type')}", fill=(255, 70, 70))

                if view_mode.startswith("So sánh 3 lớp"):
                    c_1, c_2, c_3 = st.columns(3, gap="small")
                    with c_1:
                        st.image(im_clean_vis, use_container_width=True, caption="1) Nhãn gốc sạch BDD100K")
                    with c_2:
                        st.image(im_err_vis, use_container_width=True, caption="2) Phần đánh label sai (GT Lỗi)")
                    with c_3:
                        st.image(im_tl, use_container_width=True, caption="3) Tool bắt (Xanh: Đúng | Cam: Nhầm | Đỏ: Sót)")
                elif "Nhãn gốc sạch" in view_mode:
                    st.image(im_clean_vis, use_container_width=True, caption="1) Nhãn gốc sạch BDD100K (annotations_clean.json)")
                elif "Phần bị đánh sai" in view_mode:
                    st.image(im_err_vis, use_container_width=True, caption="2) Nhãn đang có + Phần đánh label sai (ground_truth_errors.json)")
                else:
                    st.image(im_tl, use_container_width=True, caption="3) Tool nhận diện (Xanh lá: Đúng TP | Cam: Báo nhầm FP | Đỏ: Bỏ sót FN)")

            tool_verdicts.sort(
                key=lambda item: (
                    1 if item[1].startswith("✅") else 0,
                    float(getattr(item[0], "risk_contribution", 0.0)),
                ),
                reverse=True,
            )

            tbl_rows = []
            for reg, verdict in tool_verdicts:
                tbl_rows.append({
                    "Kết luận": verdict,
                    "Độ tự tin (Risk)": round(float(getattr(reg, "risk_contribution", 0.0)), 1),
                    "Loại lỗi": reg.issue_type,
                    "Mức độ": reg.severity,
                    "Chi tiết từ Tool": reg.message_vi,
                })
            for mg in missed_gts:
                tbl_rows.append({
                    "Kết luận": "❌ BỎ SÓT (FN)",
                    "Độ tự tin (Risk)": 0.0,
                    "Loại lỗi": mg.get("type", ""),
                    "Mức độ": "GT",
                    "Chi tiết từ Tool": f"Lỗi thật trên '{mg.get('category', '')}' nhưng tool chưa bắt được.",
                })
            if tbl_rows:
                st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)
            else:
                st.success("✅ Ảnh sạch gốc BDD100K và tool cũng không báo lỗi giả nào!")

    # ------------------------------------------------------------------
    # TAB 6: DOMAIN ADAPTATION & ACTIVE LEARNING LAB
    # ------------------------------------------------------------------
    with tab_da_al:
        st.subheader("🧠 Phòng Thí Nghiệm Domain Adaptation (Thích nghi miền) & Online Active Learning")
        st.caption(
            "Chứng minh thực nghiệm khả năng thích nghi từ miền Ban ngày sang Ban đêm/Mưa sương (Domain Adaptation) "
            "và cơ chế tự thông minh lên ngay khi Reviewer bấm duyệt (Online Active Label Cleaning)."
        )

        da_col1, da_col2 = st.columns(2, gap="large")

        with da_col1:
            st.markdown("#### 1️⃣ Kiểm chứng Kháng Lệch Miền (`Daytime -> Night & Adverse Weather`)")
            cd_df = bundle.get("cross_domain_df", pd.DataFrame())
            if isinstance(cd_df, pd.DataFrame) and not cd_df.empty:
                fig_cd = px.bar(
                    cd_df,
                    x="method",
                    y=["error_recall_at_20pct", "safety_critical_recall_at_20pct", "precision_at_20pct"],
                    barmode="group",
                    labels={"value": "Tỷ lệ (%)", "method": "Cấu hình", "variable": "Chỉ số"},
                    title="Chấm điểm Mù trên Tập Ảnh Đêm & Mưa (Khi chỉ học từ Ảnh Ban Ngày)",
                )
                fig_cd.update_layout(height=360, legend_title_text="")
                st.plotly_chart(fig_cd, use_container_width=True)
                st.dataframe(cd_df, use_container_width=True, hide_index=True)
            else:
                dom_counts = pd.Series(
                    [assign_frame_domain(f.scene_attrs) for f in frames_by_id.values()]
                ).value_counts().reset_index()
                dom_counts.columns = ["Tiểu miền (Operational Domain)", "Số lượng Frame"]
                st.dataframe(dom_counts, use_container_width=True, hide_index=True)
                st.info("Chạy `python scripts/evaluate_m13_project_readiness.py` để nạp bảng thực nghiệm Cross-Domain đầy đủ.")

        with da_col2:
            st.markdown("#### 2️⃣ Đường cong Tăng trưởng `Recall` nhờ Online Active Learning")
            al_df = bundle.get("al_curve_df", pd.DataFrame())
            if isinstance(al_df, pd.DataFrame) and not al_df.empty:
                fig_al = go.Figure()
                fig_al.add_trace(
                    go.Scatter(
                        x=al_df["budget_pct"],
                        y=al_df["static_recall_pct"],
                        mode="lines+markers",
                        name="SpotlightQC Tĩnh (Không phản hồi)",
                    )
                )
                fig_al.add_trace(
                    go.Scatter(
                        x=al_df["budget_pct"],
                        y=al_df["active_learning_recall_pct"],
                        mode="lines+markers",
                        name="SpotlightQC + Online Active Learning",
                    )
                )
                fig_al.update_layout(
                    height=360,
                    title="Tốc độ Bắt lỗi theo Ngân sách Duyệt (0% -> 20% Batch)",
                    xaxis_title="% Batch đã kiểm duyệt",
                    yaxis_title="% Tổng lỗi bắt được (Error Recall)",
                )
                st.plotly_chart(fig_al, use_container_width=True)

            sim_c1, sim_c2 = st.columns(2)
            if sim_c1.button("⚡ Mô phỏng thử 20 cú click Reviewer trên Tab 1", use_container_width=True):
                for q_sim in base_queue[:20]:
                    gt_it = gt_map.get(q_sim.image_id)
                    if gt_it is not None:
                        st.session_state.review_decisions[q_sim.image_id] = (
                            "confirmed_bug" if gt_it.get("has_error") else "clean_pass"
                        )
                st.rerun()
            if sim_c2.button("🧹 Xóa lịch sử phản hồi Active Learning", use_container_width=True):
                st.session_state.review_decisions = {}
                st.rerun()

            if al_meta["pattern_posteriors"]:
                st.markdown("##### 📊 Độ tin cậy Mẫu lỗi Học được Trực tuyến (`Beta-Binomial Posteriors`)")
                pat_rows = [
                    {
                        "Mẫu lỗi (pattern_key)": pk,
                        "Lỗi thật (TP)": int(v["tp"]),
                        "Báo giả (FP)": int(v["fp"]),
                        "Độ tin cậy hậu nghiệm": f"{v['posterior_precision'] * 100:.1f}%",
                        "Hệ số nhân": f"×{v['reliability_multiplier']:.2f}",
                    }
                    for pk, v in al_meta["pattern_posteriors"].items()
                ]
                st.dataframe(pd.DataFrame(pat_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
