# 🎯 SpotlightQC — Reviewer Prioritization Assistant (Đề tài M13)

> **Hệ thống Phân luồng Ưu tiên & Khoanh vùng Rủi ro Nhãn Đa Tín Hiệu tích hợp CVAT cho Dữ liệu Giao thông Xe tự lái (BDD100K)**  
> *Multi-Signal Explainable Review Triage & Defect Pinpointing Assistant with CVAT Integration for ADAS Datasets*

---

## 📖 Tài liệu Định hướng & Kế hoạch Tổng thể (Đọc đầu tiên)

Toàn bộ phân tích bài toán, nỗi đau thực tế của đội Data/QC, đánh giá cấu hình máy, chiến lược lấy dữ liệu BDD100K, kiến trúc 4 luồng tín hiệu và lộ trình triển khai 5 giai đoạn đã được trình bày chi tiết tại:

### 👉 **[MỞ ĐỌC BẢN KẾ HOẠCH CHI TIẾT: M13_SpotlightQC_Master_Plan.md](./M13_SpotlightQC_Master_Plan.md)**

---

## ⚡ Tóm tắt Nhanh Dự án

| Hạng mục | Nội dung |
| :--- | :--- |
| **Mã đề** | `M13` — *Annotation & QC* (Mức độ: **Nâng cao**) |
| **Dữ liệu** | `BDD100K` (10 class giao thông ADAS + thuộc tính thời tiết/ánh sáng + `occluded` / `truncated`) |
| **Đầu ra chính** | Web App **Ranked Review Queue** + **Khoanh sáng vùng nghi lỗi (Spotlight)** + **Lý do Tiếng Việt tường minh** + **Deep-Link 1-Click mở đúng Frame trên CVAT** |
| **Chỉ số mục tiêu** | • **Error Recall@20%:** `78% – 86%+` *(so với ~20% khi kiểm tra ngẫu nhiên)*<br>• **Review Time Saved:** `65% – 75%` *(Pilot thực tế trên CVAT)* |
| **Kiến trúc chạy** | **Hybrid Cloud–Local:** Kaggle GPU T4 (miễn phí) quét AI & SAHI → `app.cvat.ai` quản lý Job → Máy cá nhân (RAM 8GB chạy mượt) xử lý Luật hình học, `Cleanlab`, `LightGBM + SHAP` & Web UI |
