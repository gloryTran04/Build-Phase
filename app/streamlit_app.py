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
from src.data.bdd100k_parser import parse_bdd100k_json
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import (
    build_ranked_review_queue,
    compute_smart_stopping_summary,
    recompute_queue_with_dismissed_patterns,
)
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
    probs = ranker.predict_scores(feature_df)
    queue = build_ranked_review_queue(frames, feature_df, reasons_map, probs, config)

    summary = json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    gain_df = pd.read_csv(out_dir / "gain_curves.csv")
    imp_df = pd.read_csv(out_dir / "feature_importances.csv")
    gt_list = json.loads((data_dir / "ground_truth_errors.json").read_text(encoding="utf-8"))
    gt_map = {item["image_id"]: item for item in gt_list}

    frames_by_id = {f.image_id: f for f in frames}
    return {
        "config": config,
        "frames_by_id": frames_by_id,
        "base_queue": queue,
        "summary": summary,
        "gain_df": gain_df,
        "imp_df": imp_df,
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


def _reason_severity_vn(severity: str) -> str:
    return "🔴 Lỗi Nặng" if severity in {"CRITICAL", "HIGH"} else "🟡 Lỗi Nhẹ"


def main() -> None:
    if "dismissed_patterns" not in st.session_state:
        st.session_state.dismissed_patterns = set()
    if "review_decisions" not in st.session_state:
        st.session_state.review_decisions = {}

    bundle = load_or_build_workspace_data()
    config = bundle["config"]
    frames_by_id = bundle["frames_by_id"]
    summary = bundle["summary"]
    gt_map = bundle["gt_map"]

    live_queue = recompute_queue_with_dismissed_patterns(
        bundle["base_queue"], st.session_state.dismissed_patterns
    )

    with st.sidebar:
        st.header("🔗 Cấu hình Liên kết CVAT")
        cvat_base_url = st.text_input(
            "CVAT Server URL",
            value=str(config.get("cvat", {}).get("base_url", "https://cvat.edufun.ai")),
        ).rstrip("/")
        cvat_task_id = st.number_input("Task ID trên CVAT", min_value=1, value=90, step=1)
        cvat_job_id = st.number_input("Job ID trên CVAT", min_value=1, value=298, step=1)
        xml_sample_path = PROJECT_ROOT / "data" / "sample_cvat_export.xml"
        if xml_sample_path.exists():
            st.download_button(
                "📥 Tải CVAT XML 1.1 để Import",
                data=xml_sample_path.read_bytes(),
                file_name="m13_real_street_cvat.xml",
                mime="application/xml",
                use_container_width=True,
            )
        st.caption(
            "Bản MVP chạy mẫu trên **ảnh đường phố thật** (nhiều ô tô, xe buýt, đèn giao thông, người đi bộ) đã tiêm lỗi gán nhãn & chạy YOLOv8n + SAHI."
        )

    for q_item in live_queue:
        q_item.cvat_url = f"{cvat_base_url}/tasks/{int(cvat_task_id)}/jobs/{int(cvat_job_id)}?frame={q_item.cvat_frame}"

    pilot_metrics = summary["comparison"][-1]
    rand_metrics = summary["comparison"][0]

    # Header & Top KPIs
    st.title("🎯 SpotlightQC — Trợ lý Ưu tiên & Khoanh vùng Rủi ro Nhãn (M13)")
    st.caption(
        "Dữ liệu giao thông xe tự lái BDD100K • Động cơ 4 luồng tín hiệu (SAHI + Cleanlab Margin + Luật Hình học + Tốc độ gán) • Tích hợp Deep-Link CVAT"
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Tổng số Frame trong Batch",
        f"{len(live_queue)} ảnh",
        f"{sum(1 for q in live_queue if q.priority_tier in {'CRITICAL', 'HIGH'})} ca nguy cơ cao",
    )
    kpi2.metric(
        "Recall lỗi trong Top 20%",
        f"{pilot_metrics['error_recall_at_20pct']:.1f}%",
        f"+{pilot_metrics['error_recall_at_20pct'] - rand_metrics['error_recall_at_20pct']:.1f}% so với Random",
    )
    kpi3.metric(
        "Safety-Critical Recall @ 20%",
        f"{pilot_metrics['safety_critical_recall_at_20pct']:.1f}%",
        "Ưu tiên Người đi bộ & Xe 2 bánh",
    )
    kpi4.metric(
        "Thời gian Review Tiết kiệm",
        f"{pilot_metrics['review_time_saved_top20_pct']:.1f}%",
        f"{pilot_metrics['top20_review_minutes']:.1f}p thay vì {pilot_metrics['baseline_100pct_minutes']:.1f}p",
    )

    tab_work, tab_lead, tab_import, tab_diff = st.tabs(
        [
            "🔍 1. Bàn làm việc Reviewer (Spotlight Queue)",
            "📊 2. Dashboard Nhóm trưởng QC & Điểm dừng Thông minh",
            "📥 3. Kiểm duyệt Batch Mới (Upload CVAT XML / BDD100K JSON)",
            "⚡ 4. Demo Thực chiến: Soi Vết Sửa Bài (Pre-label Diff)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: REVIEWER WORKSPACE
    # ------------------------------------------------------------------
    with tab_work:
        col_q, col_canvas, col_reason = st.columns([1.15, 2.25, 1.35], gap="medium")

        with col_q:
            st.subheader("📋 Hàng đợi Ưu tiên")
            scope_opt = st.selectbox(
                "Phạm vi lọc hàng đợi",
                ["Top 20% Nguy cơ cao nhất (Khuyên dùng)", "Toàn bộ Batch (100%)", "Chỉ mức CRITICAL (🔴)"],
            )
            issue_filter = st.selectbox(
                "Lọc theo nhóm lỗi nghi ngờ",
                [
                    "Tất cả loại lỗi",
                    "MISSING_OBJECT",
                    "CLASS_CONFUSION",
                    "OCCLUSION_CONFLICT",
                    "BOUNDARY_MISMATCH",
                    "DUPLICATE_BOX",
                    "PERSPECTIVE_OUTLIER",
                    "RUSHED_ANNOTATION",
                ],
            )

            filtered_q = list(live_queue)
            if scope_opt.startswith("Top 20%"):
                filtered_q = filtered_q[: max(1, int(len(filtered_q) * 0.20))]
            elif scope_opt.startswith("Chỉ mức"):
                filtered_q = [q for q in filtered_q if q.priority_tier == "CRITICAL"]

            if issue_filter != "Tất cả loại lỗi":
                filtered_q = [
                    q for q in filtered_q if any(r.issue_type == issue_filter for r in q.reasons)
                ]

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
            st.link_button(
                f"🚀 Mở thẳng Frame #{selected_item.cvat_frame} trên CVAT",
                selected_item.cvat_url,
                use_container_width=True,
                type="primary",
            )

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
            min_value=5,
            max_value=100,
            value=20,
            step=5,
        )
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
    # TAB 3: IMPORT REAL CVAT XML OR BDD100K JSON BATCH
    # ------------------------------------------------------------------
    with tab_import:
        st.subheader("📥 Tải lên File Xuất từ CVAT (`CVAT for Images 1.1 XML`) hoặc `BDD100K JSON`")
        st.write(
            "Dùng trực tiếp cho quy trình thực tế của đội Data: Xuất file nhãn từ Job trên `app.cvat.ai`, thả vào đây để nhận ngay Hàng đợi Ưu tiên + Deep-Link sửa lỗi."
        )
        ic1, ic2 = st.columns(2)
        cvat_task_input = ic1.number_input("CVAT Task ID", min_value=1, value=101)
        cvat_job_input = ic2.number_input("CVAT Job ID", min_value=1, value=201)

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
            clean_frames_all = parse_bdd100k_json(
                clean_json_path, images_dir=PROJECT_ROOT / "data" / "images_subset_2k"
            )
            crowded_frame = max(clean_frames_all, key=lambda f: len(f.annotations))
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


if __name__ == "__main__":
    main()
