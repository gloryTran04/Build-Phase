# 🎯 SpotlightQC — Reviewer Prioritization Assistant (Đề tài M13)

> **Hệ thống Phân luồng Ưu tiên & Khoanh vùng Rủi ro Nhãn Đa Tín Hiệu tích hợp CVAT cho Dữ liệu Giao thông Xe tự lái (BDD100K)**  
> *Multi-Signal Explainable Review Triage & Defect Pinpointing Assistant with CVAT Integration for ADAS Datasets*

---

## 📖 Tài liệu Định hướng & Báo cáo Thực nghiệm MVP

- 👉 **[Bản Kế hoạch & Kiến trúc Chi tiết (M13_SpotlightQC_Master_Plan.md)](./M13_SpotlightQC_Master_Plan.md)**
- 📊 **[Báo cáo Kết quả Thực nghiệm MVP (outputs/BENCHMARK_REPORT.md)](./outputs/BENCHMARK_REPORT.md)**

---

## 🚀 Hướng dẫn Chạy Nhanh Bản MVP trên Máy Mac

### 1. Chạy toàn bộ bộ kiểm thử tự động (`pytest` — 9 bài test Unit + E2E + Headless Web UI)
```bash
.venv/bin/pytest -v
```

### 2. Chạy Pipeline Thực nghiệm Benchmark 500 Frames & Xuất Hàng đợi Ưu tiên
```bash
.venv/bin/python -m src.cli --frames 500
```
Kết quả sinh tự động trong thư mục `outputs/`:
- `outputs/ranked_review_queue.json`: Hàng đợi ưu tiên kèm điểm rủi ro `0–100`, tọa độ vùng nghi sai, lời giải thích Tiếng Việt và Deep-Link CVAT.
- `outputs/BENCHMARK_REPORT.md` & `outputs/benchmark_comparison.csv`: Bảng đối chứng `Baseline → Pilot` (`Error Recall@20%`, `Safety Recall@20%`, `Review Time Saved`).

### 3. Mở Giao diện Web App Tương tác `SpotlightQC`
```bash
.venv/bin/streamlit run app/streamlit_app.py
```
Gồm 3 phân hệ:
1. **🔍 Bàn làm việc Reviewer:** Hàng đợi ưu tiên + Chế độ **Soi đèn Spotlight** khoanh đúng tọa độ nghi sót/sai + Thẻ lý do Tiếng Việt + Nút nhảy 1-Click sang `app.cvat.ai` + Nút **Báo giả (1-Click Active Pattern Suppression)**.
2. **📊 Dashboard Nhóm trưởng QC:** Thanh trượt Ngân sách Thời gian + Đèn báo **Điểm dừng An toàn (Smart Stopping)** + Biểu đồ đường cong bắt lỗi tích lũy.
3. **📥 Kiểm duyệt Batch Mới:** Upload trực tiếp file xuất `CVAT for Images 1.1 (.xml)` hoặc `BDD100K (.json)` để chấm điểm ngay.

---

## ☁️ Dữ liệu thật + Train YOLOv11m trên Google Colab (GPU T4 miễn phí, tự lưu Drive)
- **`notebooks_cloud/M13_Colab_Data_Train_AutoResume.ipynb`** — 1 notebook làm trọn: tải BDD100K từ Kaggle → lọc 12.000 ảnh train / 1.500 ảnh val / 2.000 ảnh benchmark → train `YOLOv11m` → đánh giá mAP → dự đoán Full-frame + `SAHI` → xuất `model_predictions.parquet` + OpenVINO.
- **Tự lưu lên Google Drive** (`MyDrive/SpotlightQC_M13/`): `last.pt` sau mỗi epoch, dự đoán mỗi 100 ảnh. Bị ngắt thì bấm `Runtime → Run all` lại là chạy tiếp.
- Mở trên Colab: `File → Upload notebook` (hoặc mở từ GitHub nếu repo để public).
- Các script `00_`, `01_`, `02_` là bản cũ để tham khảo.
- Test của notebook (chạy ngoài Colab với dữ liệu giả lập): `.venv/bin/pytest -v tests/test_colab_notebook.py`.
