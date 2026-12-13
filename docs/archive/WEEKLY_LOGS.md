> Tài liệu lưu trữ của bản trước (7 bộ bắt lỗi, `src/api/state.py`). Code hiện tại có 12 bộ bắt lỗi và kiến trúc mô tả trong [docs/ARCHITECTURE.md](../ARCHITECTURE.md).

# Nhật ký Công việc Theo Tuần (Weekly Logs) — Nhóm T51 (Đề tài M13 · SpotlightQC)

> Tài liệu tổng hợp quá trình làm việc thực tế của **Nhóm T51** (5 thành viên: **Trần Quang Vinh**, **Phạm Công Bằng**, **Trần Trọng Thái**, **Vũ Minh Châu**, **Nguyễn Thị Hương Giang**) đối chiếu theo lịch sử commit trên GitHub (`2026-12-02` → `2026-12-12`).

---

## Tuần 1 (02/12/2026 – 06/12/2026): Khởi tạo, Chuẩn hóa Dữ liệu BDD100K/CVAT & MVP 4-Signal

- **Mục tiêu tuần:** Chốt đặc tả đề tài M13, phân chia gói 2.000 ảnh BDD100K 6-class cho 5 thành viên gán/kiểm nhãn trên CVAT, xây dựng lõi 4 luồng tín hiệu và MVP đầu tiên.
- **Công việc đã hoàn thành:**
  - `2026-12-02` (`21c547a`): Hoàn thiện kế hoạch tổng thể `M13_SpotlightQC_Master_Plan.md`, cấu trúc thư mục và khởi tạo repository nhóm.
  - Chuẩn hóa bộ dữ liệu **2.000 ảnh BDD100K (6-class cốt lõi: `car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus`)** chia đều 5 thành viên (`Vinh`, `Bằng`, `Thái`, `Châu`, `Giang`) kiểm nhãn thực tế trên CVAT.
  - `2026-12-03` (`ff6cf41`): Cài đặt **SpotlightQC MVP** gồm:
    - Engine trích xuất tín hiệu (`src/signals/`), Meta-Ranker (`src/ranker/meta_ranker.py`), tính toán `Recall@K` (`src/evaluation/metrics.py`).
    - Cầu nối `CVAT 1.1 XML` (`src/cvat_bridge/client.py`), giao diện Streamlit ban đầu (`app/streamlit_app.py`) và 9 bài kiểm thử tự động đầu tiên.
- **Phân công thành viên:**
  - **Trần Quang Vinh:** Kiến trúc lõi Ranking Engine, Signal Extractor, Meta-Ranker và kiểm thử `pytest`.
  - **Phạm Công Bằng:** Preflight dữ liệu BDD100K, tạo Task/Job trên CVAT và huấn luyện model cơ sở `YOLO26m`.
  - **Trần Trọng Thái, Vũ Minh Châu, Nguyễn Thị Hương Giang:** Tham gia gán & rà soát nhãn 6-class trên CVAT cho tập 2.000 ảnh và thu thập các lỗi nhãn thực tế (`occluded`, `truncated`, `boundary`, `class confusion`).

---

## Tuần 2 (07/12/2026 – 12/12/2026): Nâng cấp Thuật toán, Webapp Production & Deploy Live

- **Mục tiêu tuần:** Thay thế giao diện MVP bằng Webapp Production (`FastAPI + React`), nâng cấp thuật toán (CCCL, Domain Adaptation, Online Active Learning, Mask Union `200×200`), xây dựng bộ kiểm thử cân bằng và triển khai Live MVP.
- **Công việc đã hoàn thành:**
  - `2026-12-10` (`4c5c2cb`): Nâng cấp lõi thuật toán & Webapp v2.0:
    - Bổ sung **CCCL (`cccl_confident_learning.py`)** với `Hungarian 2 vòng` (*Sloppy-Box Recovery*) và `Containment Suppression`.
    - Bổ sung **Domain Adaptation (`domain_adaptation.py`)** cho 4 tiểu miền ánh sáng/thời tiết và **Online Active Learning (`active_learning.py`)** cập nhật tức thời.
    - Xây dựng Backend **FastAPI** (`src/api/server.py`, `state.py`) và Frontend **React 18 + TypeScript + Tailwind** (`web/`).
  - `2026-12-11` (`0e09b7f`): Thiết kế lại **SpotlightQC Workstation**:
    - Thu gọn panel tối đa không gian ảnh (`Q`, `]`), **Hover-to-Zoom & Click-to-Lock**, **Bảng soi 3 lớp (`Crop Inspector`) & Lightbox**, tinh gọn còn **7 bộ Detector thực tế** và hệ thống phím tắt đầy đủ.
  - `2026-12-12` (`c3a884d`, `e01801a`, `0039e44`, `9d67a5b`, `209dbe7`):
    - Tinh chỉnh rule `OCCLUSION_CONFLICT` (`Mask Union 200×200`) & `TRUNCATION_CONFLICT`; đóng gói bộ kiểm thử **`sample_1k_balanced_cleaned`** (1.000 ảnh: `97.0% Direct Recall`, `81.0% @20%`) và **`sample_task_200_40err`** (200 ảnh mặc định: `95.0% Direct Recall`, `82.5% @20%`).
    - Tinh gọn giao diện còn **3 Tab chính** (`Triage & Box Editor`, `Queue Data Table`, `CVAT Sync & Upload`), hoàn thiện cấu hình `render.yaml` + `requirements-render.txt` và triển khai **Live MVP** tại https://build-phase-bang-deploy-2.onrender.com.
    - Hoàn thiện bộ tài liệu kỹ thuật nộp BTC (`README.md`, `docs/ARCHITECTURE.md`, `docs/DESIGN_SPEC.md`, `docs/TESTING.md`, `docs/WEEKLY_LOGS.md`) và chạy xác minh kiểm thử `pytest` + `npm run build`.
- **Phân công thành viên:**
  - **Trần Quang Vinh:** Thuật toán `CCCL`, `Domain Adaptation`, `Active Learning`, Backend FastAPI & Frontend React.
  - **Phạm Công Bằng:** Tối ưu bộ dữ liệu 1.000 Balanced & 200 ảnh, tinh chỉnh rule hình học, tinh gọn UI và deploy lên Render.
  - **Trần Trọng Thái, Vũ Minh Châu, Nguyễn Thị Hương Giang:** Kiểm thử giao diện thực tế, đối chiếu lỗi trên CVAT, chuẩn bị Slide thuyết trình và kịch bản Demo Day.
