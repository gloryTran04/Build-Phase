# KICKOFF PRE-FLIGHT & CHECKLIST DUYỆT ĐẠT TỪNG BƯỚC — M13 (SPOTLIGHTQC)

> Tài liệu này trả lời 2 câu hỏi cốt lõi trước khi cả nhóm 5 người chạy song song:
> 1. **Ngay bây giờ phải dọn/làm gì trước để cả nhóm chạy được mà không đụng code hay lệch dữ liệu?**
> 2. **Checklist Duyệt (Pass/Fail bằng lệnh thật)** để kiểm tra xem mỗi bước đã làm **ĐÚNG** hay chưa.

---

## PHẦN 1: PHẢI LÀM GÌ NGAY BÂY GIỜ TRƯỚC KHI CẢ NHÓM CHẠY? (BƯỚC 0 — PRE-FLIGHT)

Qua quét thực tế trên máy và cả 2 thư mục (`d:\tool_buildphase` và repo nhóm `gloryTran04/Build-Phase`), hiện có **4 điểm nghẽn** cần xử lý dứt điểm **trước khi chia 5 người code song song**:

1. **Chốt 1 Repo duy nhất & dọn sạch code đang sửa dở (Chống conflict):**
   - Hiện repo `Build-Phase` đang có **17 file sửa/mới chưa commit lên GitHub** (`14 modified + 3 untracked` như `prelabel_diff.py`, `real_coco_runner.py`, UI 4 Tab, `geometry_rules.py`...).
   - **Việc phải làm:** Leader chốt commit sạch các thay đổi hợp lệ lên `main` của `gloryTran04/Build-Phase` (hoặc đồng bộ sang repo thống nhất của nhóm), rồi **mỗi người tự tạo 1 nhánh riêng** (`feat/track1-data-sahi`, `feat/track2-matching`, `feat/track3-cleanlab`, `feat/track4-geometry`, `feat/track5-ranker-ui`), tuyệt đối không code trực tiếp chung nhánh `main`.
2. **Đồng bộ môi trường Python & cài nốt 5 thư viện còn thiếu trong Plan:**
   - Khi kiểm tra trực tiếp trên máy: `Python 3.13.5`, `CUDA GPU (NVIDIA GeForce RTX 3050 Ti Laptop GPU)`, `torch`, `ultralytics`, `streamlit`, `scikit-learn`, `scipy`, `pyarrow` đã **OK**.
   - **Đang THIẾU 5 thư viện nâng cao trong Plan:** `lightgbm`, `shap`, `cleanlab`, `cvat-sdk`, `sahi` (hiện chưa nằm trong `Build-Phase/requirements.txt`).
   - **Việc phải làm:** Chốt xem nhóm cài đầy đủ (`lightgbm`, `shap`, `cleanlab`, `cvat-sdk`) trên máy Local và dùng `sahi` trên Kaggle, đồng thời cập nhật `requirements.txt` để 5 máy cài giống hệt nhau.
3. **Khóa cứng "Hợp đồng Dữ liệu & Cột Đặc trưng" (Schema Contract):**
   - Cả 5 người phải **không tự ý đổi tên trường** trong `src/schemas.py` (`BBoxAnnotation`, `ModelPrediction`, `SceneAttributes`, `FrameRecord`), `configs/config.yaml`, và tên cột đầu vào của `RANKER_FEATURE_COLS` trong `src/ranker/meta_ranker.py` (Track 4 giữ nguyên 7 cột `geom_*` khi nâng cấp logic bên trong!).
   - Cấu hình `cvat: default_task_id / default_job_id` trong `configs/config.yaml` hiện đang là `101 / 201` (giá trị mẫu) — Track 5 cập nhật ID thật sau khi tạo Project trên `app.cvat.ai`.
4. **Chốt Nguồn Dữ liệu Dùng chung (`GATE 1`):**
   - Hiện `Build-Phase/data/images_subset_2k/` mới chỉ chứa **21 ảnh COCO128**, chưa có 2.000 ảnh BDD100K thật.
   - **Việc phải làm:** 1 người chạy ngay `notebooks/01_prepare_bdd100k_subset.py` trên Kaggle, chia link gói `.zip` (~380 MB) cho cả 5 máy, rồi chạy `error_simulator.py` với `seed=42` tạo bộ `annotations_noisy_eval.json` cố định để **5 người đánh giá trên cùng 1 đề thi**.

---

## PHẦN 2: CÁC BƯỚC ĐÃ CHẠY SẴN CHO BẠN NGAY TRÊN MÁY (BASELINE 0 & SCRIPT KIỂM TRA)

Mình đã chạy thực tế các bước kiểm tra ban đầu và đóng gói luôn công cụ kiểm duyệt tại `d:\tool_buildphase\scripts\preflight_verify.py`:

| Hạng mục đã chạy | Kết quả thực tế đo được | Ý nghĩa |
| :--- | :--- | :--- |
| **1. Kiểm tra GPU & Python** | `Python 3.13.5`, `CUDA: True` (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`), Core packages OK; thiếu `lightgbm`, `shap`, `cleanlab`, `cvat_sdk`, `sahi` | Chạy tốt toàn bộ Pipeline Local + thử nghiệm nhỏ bằng GPU; cần `pip install` bổ sung cho các bước dùng `cvat_sdk`/`lightgbm`/`shap`/`cleanlab`. |
| **2. Chạy toàn bộ Unit Test** | `Build-Phase`: `10 passed in 7.02s` \| `d:\tool_buildphase`: `5 passed in 23.94s` | Code khung hiện tại hoạt động bình thường, chưa bị gãy test nào. |
| **3. Audit Baseline 0 cho Bằng (`geometry_rules.py` — 21 ảnh COCO128 sạch, 138 boxes)** | `PERSPECTIVE_OUTLIER`: **15 lỗi giả trên 8/21 ảnh (38.1%)**; `DUPLICATE_BOX`: 2; `TRUNCATION_CONFLICT`: 1; `OCCLUSION_CONFLICT`: 0 | Chứng minh ngay **bug thật**: rule phối cảnh hiện tại báo oan nặng trên ảnh ngoài góc máy dashcam 1280×720 (`000000000074.jpg` nổ 6 box pedestrian giả!). |
| **4. Audit Baseline 0 trên 500 frame Synthetic (`1280×720`)** | Clean frames: chỉ `3` `TRUNCATION_CONFLICT`. Noisy frames: `OCCLUSION` (Prec `95.0%`, Rec `95.0%`), `DUPLICATE` (`100%`/`100%`), `PERSPECTIVE` (`100%`/`100%`), `TRUNCATION` (`28.6%`/`100.0%`) | Trên giả lập khớp đúng quy luật nên số rất đẹp, nhưng `TRUNCATION` vẫn bị dính FP do box lỏng chạm biên và ảnh thật hoàn toàn khác. |

---

## PHẦN 3: CHECKLIST DUYỆT ĐẠT TỪNG BƯỚC (PASS / FAIL GATES)

### Gate 0 — Checklist Duyệt Trước Khi Cả Nhóm Tỏa Ra Làm Song Song
Chạy lệnh kiểm tra tự động:
```powershell
python d:\tool_buildphase\scripts\preflight_verify.py --repo <duong_dan_toi_repo_Build-Phase>
```
**Điều kiện Đạt (Chỉ bắt đầu chia nhánh code khi tất cả đạt):**
- [ ] `[PASS]` trên mục `Core MVP Python packages` và `Automated unit test suite (pytest)` (0 failed).
- [ ] `[PASS]` trên mục `Git clean working tree` (không còn 17 file lơ lửng chưa commit trước khi 5 người tách nhánh).
- [ ] Đã thống nhất rõ các thư viện nâng cao (`lightgbm`, `shap`, `cleanlab`, `cvat-sdk`, `sahi` trên Kaggle) và cập nhật vào `requirements.txt`.
- [ ] Cả 5 người đọc & cam kết giữ nguyên tên field trong `src/schemas.py` và 7 tên feature `geom_*` đầu ra của `geometry_rules.py`.

---

### Gate 1, 2, 3 — Checklist Duyệt Giao Điểm Giữa 5 Người
- [ ] **Duyệt `GATE 1` (Track 1 mở khóa):** `data/images_subset_2k/` có đủ **`2.000` file `.jpg` BDD100K**, có `annotations_clean.json` khớp `2.000` frame, `preflight_verify.py` báo `[PASS] GATE 1`.
- [ ] **Duyệt `GATE 2` (Track 1 + Track 3 mở khóa):** File `data/model_predictions.parquet` đọc được bằng `pandas.read_parquet()`, có đủ cả `source == "full"` và `source == "sahi"`, **và cột `class_probs_json` chứa xác suất đủ `10` class BDD100K** (không còn bị rỗng 9 class kia như bản cũ).
- [ ] **Duyệt `GATE 3` (Track 5 + Cả nhóm mở khóa Pilot):** Chạy `python -m src.cli` trên 2.000 ảnh BDD100K cho ra bảng so sánh **Random vs Box-Count vs Single-YOLO vs Analytical Prior vs 5-Fold GBDT**, với `Error Recall @ Top 20% >= 78%` (và báo cáo rõ nếu dữ liệu thật có sai lệch).

---

### Checklist Duyệt Từng Bước Riêng Cho Bằng (Track 4 — Sai Thuộc Tính & Hình Học)

Mỗi bước **B1 → B6** dưới đây chỉ được đánh dấu **ĐẠT** khi có bằng chứng kiểm tra cụ thể:

- [ ] **Bước B1 — Baseline 0 & Test chạy thông *(Làm ngay)*:**
  - *Kiểm tra:* Chạy `python -m pytest tests/test_signals.py -v` và `python scripts/evaluation/preflight_verify.py --repo <Build-Phase>`.
  - *Tiêu chí Duyệt Đạt:* Unit test xanh 100%; có bảng thống kê Baseline 0 ghi rõ số ca báo oan trên 21 ảnh COCO128 và Precision/Recall từng lỗi trên 500 frame synthetic.
- [ ] **Bước B2 — Audit Nhãn Sạch BDD100K *(Đợi `GATE 1`)*:**
  - *Kiểm tra:* Chạy `geometry_rules.py` lên `data/annotations_clean.json` (2.000 ảnh BDD100K thật).
  - *Tiêu chí Duyệt Đạt:* Có file thống kê tổng số cảnh báo tự nổ chia theo 4 loại (`OCCLUSION`, `TRUNCATION`, `DUPLICATE`, `PERSPECTIVE`) và bảng phân loại tay ~50 ca mẫu (% báo oan thật vs % lỗi gốc BDD100K — giữ lại 1–2 ảnh BDD100K sai thật nếu có).
- [ ] **Bước B3 — Nâng cấp Thuật toán Zero-AI & Sửa Bug *(Làm liền sau B2)*:**
  - *Kiểm tra:* Cập nhật `src/signals/geometry_rules.py` + thêm unit test mới vào `tests/test_signals.py` rồi chạy `pytest -v` và script Audit lại trên ảnh sạch + synthetic.
  - *Tiêu chí Duyệt Đạt:*
    1. `OCCLUSION_CONFLICT`: Dùng lọc chiều sâu `y2` + **Mask Union** nhiều box + loại `traffic light/traffic sign` (test case nhiều xe cùng che 1 xe phải PASS).
    2. `PERSPECTIVE_OUTLIER`: Dùng **Z-score ($> 3.0$) trên cặp `(y_max, height)` fit từ BDD100K** (hoặc `IsolationForest`) + cờ tắt/bảo vệ cho ảnh non-dashcam — tỷ lệ báo oan trên 21 ảnh COCO128 giảm mạnh so với `38.1%` ban đầu!
    3. `DUPLICATE_BOX`: Có thêm **IoA** bắt box lồng trong box to; vẫn giữ nguyên 7 tên khóa feature `geom_*` trả về để không gãy `meta_ranker.py`.
- [ ] **Bước B4 — Thực nghiệm Đối chứng Bằng GPU 3050 Ti *(Làm liền sau B2)*:**
  - *Kiểm tra:* Chạy thử `Depth Anything V2 Small` (`half=True`, `batch=1`) trên 50–100 ảnh khó (đường dốc / đèn treo cao) bằng RTX 3050 Ti, không tràn 4GB VRAM.
  - *Tiêu chí Duyệt Đạt:* Có con số cụ thể: luật `y2` sai khác với Depth map bao nhiêu % ca, và tốc độ xử lý `ms/ảnh` chênh nhau bao nhiêu lần để làm bằng chứng phản biện.
- [ ] **Bước B5 — Ablation trên 2.000 ảnh vào `Meta-Ranker` *(Đợi `GATE 2`)*:**
  - *Kiểm tra:* Chạy `meta_ranker.py` so sánh cấu hình **Không có Stream 2 (`geom_*`)** vs **Có Stream 2 bản nâng cấp**.
  - *Tiêu chí Duyệt Đạt:* Có bảng so sánh `Error Recall@20%`, `Precision@20%`, và thứ hạng độ quan trọng của các cột `geom_*` trong `outputs/feature_importances.csv`.
- [ ] **Bước B6 — Kiểm thử UI + CVAT Pilot & Chốt Slide *(Đợi `GATE 3` + Job CVAT)*:**
  - *Kiểm tra:* Mở Streamlit Tab Review + bấm Deep-Link sang `app.cvat.ai` với 1 ảnh dính lỗi `OCCLUSION_CONFLICT` hoặc `DUPLICATE_BOX`.
  - *Tiêu chí Duyệt Đạt:* Khung `bbox_hint` khoanh đúng box vi phạm, lý do Tiếng Việt khớp với loại lỗi, nút nhảy mở đúng `frame_idx` trên CVAT; xong bảng đối chiếu với `Encord Active`, `Voxel51 FiftyOne`, `Roboflow` cho Slide.
