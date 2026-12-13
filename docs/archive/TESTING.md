> Tài liệu lưu trữ của bản trước (7 bộ bắt lỗi, `src/api/state.py`). Code hiện tại có 12 bộ bắt lỗi và kiến trúc mô tả trong [docs/ARCHITECTURE.md](../ARCHITECTURE.md).

# Tài liệu Kiểm thử & Đảm bảo Chất lượng — SpotlightQC (M13 · Nhóm T51)

> Toàn bộ số liệu dưới đây được ghi nhận trực tiếp từ kết quả chạy thực tế trên mã nguồn hiện tại (`Python 3.13.5`, `pytest 9.1.1`, `Node/Vite 5.4.21`).

---

## 1. Chiến lược & Phạm vi Kiểm thử

| Tầng kiểm thử | Mục tiêu | Công cụ / File test |
| :--- | :--- | :--- |
| **1. Unit & Signal Rules** | Kiểm chứng 7 bộ detector (`CCCL`, `Hungarian 2 vòng`, `Mask Union 200×200`, `IoA`, `Truncation`, `Duplicate`) và Domain Adaptation | `tests/test_signals.py`, `tests/test_cccl_algorithm.py`, `tests/test_domain_adaptation_and_active_learning.py` |
| **2. Ranker, CVAT & E2E** | Kiểm chứng Meta-Ranker, Online Active Learning (`<50ms`), `CVAT 1.1 XML` roundtrip & đồng bộ `cvat-sdk` (mocked client) | `tests/test_ranker_cvat_and_e2e.py`, `tests/test_cvat_live_sync.py`, `tests/test_data_and_simulator.py` |
| **3. FastAPI Webapp E2E** | Kiểm chứng API `/api/health`, `/api/datasets`, `/api/frames`, live box editing, `1-Click Smart Fix`, `reset` và export 4 định dạng | `tests/test_fastapi_webapp.py` |
| **4. Frontend Type & Build** | Kiểm tra type-check TypeScript (`tsc --noEmit`) và đóng gói production (`vite build`) | `web/package.json` (`npm run build`) |
| **5. Benchmark Định lượng** | Đo `Direct Recall`, `Clean FP`, `Recall@Top20%`, `Lift@20%`, `Recall@Top30%` trên tập kiểm thử độc lập | `src/api/state.py` (`sample_1k_balanced_cleaned`, `sample_task_200_40err`) |

---

## 2. Kết quả Kiểm thử Tự động

### 2.1. Frontend TypeScript & Vite Production Build
```bash
cd web && npm run build
```
- **Kết quả:** **PASS** (`tsc --noEmit && vite build` exited with code `0` in `5.58s`)
- **Output đóng gói:** `1,592` modules transformed · `dist/assets/index-C_sTR0qL.js` (`284.04 kB`, gzip `82.09 kB`).

### 2.2. FastAPI Webapp E2E (`tests/test_fastapi_webapp.py`)
```bash
python -m pytest tests/test_fastapi_webapp.py -v
```
- **Kết quả:** **`3 / 3 PASSED`** (`105.55s`)
  - `test_webapp_datasets_and_12_detectors_summary` — **PASSED** (xác nhận nạp đúng `sample_task_200_40err` & `sample_1k_balanced_cleaned`, đủ 7 detector trên UI, chế độ `top_pct` & `auto_stop`).
  - `test_webapp_live_box_editing_smart_fix_and_exports` — **PASSED** (xác nhận sửa box trực tiếp, Smart Fix, khôi phục `reset`, và xuất 4 định dạng `cvat_xml`, `bdd100k_json`, `yolo_zip`, `triage_csv`).
  - `test_webapp_upload_real_cvat_xml_and_benchmark_switch` — **PASSED** (xác nhận chuyển đổi sang `sample_1k_balanced_cleaned` và kiểm tra `recall_pct >= 75.0`).

### 2.3. Toàn bộ Bộ Kiểm thử Core & Thuật toán (`python -m pytest -v`)
Trong lần chạy toàn bộ `41` test trên Windows (`tests/`):
- **Core Signals, CCCL, Domain Adaptation, Active Learning, Ranker, CVAT Bridge, Local Detector, Streamlit:** **`38 / 38 PASSED`**.
- **Webapp E2E (sau khi cập nhật ID bộ dữ liệu mới ở mục 2.2):** **`3 / 3 PASSED`**.
- **Lưu ý môi trường Windows (1 case):** `tests/test_colab_notebook.py::test_kaggle_credentials_new_token_and_legacy_json` chỉ fail trên Windows do hàm `Path.home()` trên Windows đọc `USERPROFILE` thay vì `HOME` (case này dành cho môi trường Linux/Google Colab).

| File Test | Số Case | Trạng thái | Ghi chú phạm vi |
| :--- | :---: | :---: | :--- |
| `test_cccl_algorithm.py` | `4` | **4/4 PASS** | CCCL thresholds, containment gap, stage-2 recovery |
| `test_signals.py` | `7` | **7/7 PASS** | Mask Union 200×200, occlusion, truncation, duplicate, SAHI |
| `test_domain_adaptation_and_active_learning.py` | `3` | **3/3 PASS** | 4 operational domains, covariate shift, online reranking |
| `test_ranker_cvat_and_e2e.py` | `3` | **3/3 PASS** | CVAT XML roundtrip, pattern suppression, E2E ranking |
| `test_cvat_live_sync.py` | `3` | **3/3 PASS** | Mocked `cvat-sdk` task/job pull & issue push dedup |
| `test_data_and_simulator.py` | `1` | **1/1 PASS** | BDD100K JSON & Parquet roundtrip |
| `test_local_detector.py` | `3` | **3/3 PASS** | Local `.pt`/`.onnx` discovery & CPU static inference |
| `test_colab_2k_da_notebook.py` | `3` | **3/3 PASS** | Notebook syntax, auto-resume ledger, sharded resume |
| `test_colab_notebook.py` | `10` | **9/10 PASS** | 1 case `HOME` env var khác biệt trên Windows (chạy trên Colab/Linux) |
| `test_fastapi_webapp.py` | `3` | **3/3 PASS** | Đã cập nhật theo `sample_task_200_40err` & `sample_1k_balanced_cleaned` |
| `test_streamlit_ui.py` | `1` | **1/1 PASS** | Tương thích ngược giao diện Streamlit |

---

## 3. Nguồn gốc Dữ liệu & Kết quả Benchmark Định lượng

### 3.1. Nguồn gốc & Tính độc lập của Bộ dữ liệu Kiểm thử
- **Nguồn dữ liệu:** Toàn bộ ảnh và nhãn chuẩn trong 2 bộ kiểm thử đều được trích xuất từ **tập Validation/Test của BDD100K (6-class giao thông: `car`, `truck`, `bus`, `pedestrian`, `traffic light`, `traffic sign`)**, sau khi đã được nhóm kiểm duyệt làm sạch nhãn gốc.
- **Tách biệt hoàn toàn với tập Train (Zero Data Leakage):** Các bộ dữ liệu này **KHÔNG nằm trong tập Train** dùng để huấn luyện 3 mô hình tham chiếu (`YOLO26m-BDD-FT`, `YOLO11m-P2`, `RT-DETR-l`). Khi đánh giá bộ xếp hạng `Meta-Ranker`, hệ thống sử dụng kiểm chứng chéo **5-Fold Out-of-Fold (`fit_predict_oof`)** nên không bao giờ chấm trên dữ liệu đã thấy lúc train.
- **Cách tạo nhãn lỗi đối chứng:** Giữ nguyên **80% ảnh sạch** và tiêm lỗi có kiểm soát (`seed=42`) vào **20% ảnh còn lại** theo đúng 7 nhóm lỗi thực tế (`CLASS_CONFUSION`, `MISSING_OBJECT`, `GHOST_BOX`, `BOUNDARY_MISMATCH`, `DUPLICATE_BOX`, `OCCLUSION_CONFLICT`, `TRUNCATION_CONFLICT`).

### 3.2. Bảng Toàn bộ Chỉ số Đánh giá (`src/evaluation/metrics.py`)

| Chỉ số đánh giá | `sample_1k_balanced_cleaned` (1.000 ảnh: 800 sạch / 200 lỗi) | `sample_task_200_40err` (200 ảnh: 160 sạch / 40 lỗi) |
| :--- | :---: | :---: |
| **Direct Recall** *(Bắt trực tiếp bởi 7 Detectors)* | **`97.0%`** (`194/200`) | **`95.0%`** (`38/40`) |
| **Báo giả ảnh sạch (Clean FP)** | `39.4%` (`315/800`) | `39.4%` (`63/160`) |
| **Error Recall @ Top 10%** | `48.5%` | `50.0%` |
| **Error Recall @ Top 20%** *(Mặc định)* | **`81.0%`** | **`82.5%`** |
| **Error Recall @ Top 30%** | **`92.0%`** | **`95.0%`** |
| **Bug Instance Recall @ Top 20%** *(Theo từng lỗi box)* | **`83.98%`** | **`88.79%`** |
| **Precision @ Top 20%** *(Độ trúng trong Top 20%)* | **`81.0%`** | **`82.5%`** |
| **Lift @ Top 20%** *(Gấp ngẫu nhiên 20%)* | **`4.05x`** | **`4.12x`** |
| **Thời gian duyệt (100% thủ công → Top 20%)** | `661.98 phút` → `77.72 phút` | `132.61 phút` → `15.59 phút` |
| **Review Time Saved @ Top 20%** | **`88.26%`** | **`88.24%`** |
| **% Ảnh cần duyệt để gom đủ 80% lỗi** | **`19.4%`** *(tiết kiệm `88.6%` thời gian)* | **`18.0%`** *(tiết kiệm `89.26%` thời gian)* |

### 3.3. Kết quả Huấn luyện Mô hình Tham chiếu (Tập Train Riêng)
Nhóm tự fine-tune và hiệu chuẩn mô hình trên tập Train riêng (`1.500` ảnh gốc + `349` ảnh tăng cường quang học Đêm/Mưa = `1.849` ảnh, tách biệt hoàn toàn với tập kiểm thử):

| Thành phần Huấn luyện | Cấu hình | Kết quả Thực tế | Ý nghĩa trong Hệ thống |
| :--- | :--- | :---: | :--- |
| **`YOLO26m-DA`** (CNN) | `40 epochs`, `imgsz=768`, `AdamW` | **`66.8% mAP50`** · `37.9% mAP50-95` | Bắt sắc biên vật thể (`car: 75.5%`, `pedestrian: 70.4%`) |
| **`RT-DETR-l`** (Transformer) | `25 epochs`, `imgsz=768` | **`69.0% mAP50`** · `39.1% mAP50-95` · `Recall 64.5%` | Giảm nhiễu bóng phản chiếu ban đêm/mưa |
| **Temperature Scaling ($T_d$)** | Hiệu chuẩn theo 4 tiểu miền | **`ECE = 1.72%`** *(Ngày)* / **`4.88%`** *(Đêm)* | Chuẩn hóa xác suất trung thực cho bộ lọc CCCL |

*(Chính vì model đơn lẻ chỉ đạt `66.8%–69.0% mAP50` và chưa thể thay thế hoàn toàn con người, việc kết hợp đa kiến trúc + 7 Detectors + Meta-Ranker mới giúp SpotlightQC nâng `Direct Recall` lên `95.0%–97.0%` và `Recall@20%` lên `81.0%–82.5%`.)*

### Lệnh tái lập kiểm thử
```bash
# 1. Kiểm thử toàn bộ Backend & Webapp E2E
python -m pytest tests/test_fastapi_webapp.py tests/test_signals.py tests/test_cccl_algorithm.py tests/test_domain_adaptation_and_active_learning.py tests/test_ranker_cvat_and_e2e.py -v

# 2. Kiểm tra Build Frontend
cd web && npm run build
```
