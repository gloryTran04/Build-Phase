> Tài liệu lưu trữ của bản trước (7 bộ bắt lỗi, `src/api/state.py`). Code hiện tại có 12 bộ bắt lỗi và kiến trúc mô tả trong [docs/ARCHITECTURE.md](../ARCHITECTURE.md).

# Tài liệu Đặc tả & Thiết kế Hệ thống — SpotlightQC (M13 · Nhóm T51)

> **Phiên bản:** `2.0.0` (Release `209dbe7`) · **Live MVP:** https://build-phase-bang-deploy-2.onrender.com

---

## 1. Đặc tả Yêu cầu Hệ thống

### 1.1. Yêu cầu Chức năng (Functional Requirements)
| Mã | Nhóm | Mô tả chi tiết (đã cài đặt thực tế) |
| :--- | :--- | :--- |
| **FR-01** | **Nạp & Chuyển đổi Dữ liệu** | Tự động nạp bộ mặc định `sample_task_200_40err` (200 ảnh) và hỗ trợ chuyển đổi 1-click sang `sample_1k_balanced_cleaned` (1.000 ảnh), `sample_1k_goc_cleaned`, `sample_task_100_20err`; hỗ trợ upload file `.xml` (CVAT 1.1), `.json` (BDD100K), `.zip` (YOLO + ảnh). |
| **FR-02** | **7 Bộ Phát hiện Lỗi** | Chấm lỗi từng frame và từng box theo 7 detector thực tế (`CLASS_CONFUSION`, `MISSING_OBJECT`, `GHOST_BOX`, `BOUNDARY_MISMATCH`, `DUPLICATE_BOX`, `OCCLUSION_CONFLICT`, `TRUNCATION_CONFLICT`), kèm `bbox_hint` và giải thích tiếng Việt (`message_vi`). |
| **FR-03** | **Xếp hạng Rủi ro & Slice** | Chấm điểm rủi ro `0–100` (`priority_tier`: `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`); cho phép cắt hàng đợi theo 5 chế độ: `Top K%` (`top_pct`), `Auto-Stop` (`auto_stop`), `Risk ≥ X` (`min_risk`), `CRITICAL Only` (`critical_only`), `Full Batch` (`full`). |
| **FR-04** | **Lọc Đa chiều** | Lọc theo **Domain** (`daytime_clear`, `dawn_dusk`, `night_clear`, `adverse_weather`), **7 Defect Detectors** (tự động mở hàng đợi & nhảy ảnh lỗi đầu tiên), **Tier**, **Edited Only**, và **Search**. |
| **FR-05** | **Soi & Sửa Nhãn Trực tiếp** | Hiển thị ảnh `1280×720`, tự phát sáng box lỗi, **Hover-to-Zoom & Click-to-Lock**, **Bảng soi 3 lớp** (`Ảnh gốc` · `Nhãn người gán` · `Tool phát hiện`), kéo sửa **8 chốt góc**, vẽ box mới (`N`), bật lớp AI (`M`), **1-Click Smart Fix** (`relabel`, `add_box`, `delete_box`, `set_occluded`, `set_truncated`, `snap_bbox`). |
| **FR-06** | **Live Rescore & Active Learning** | Chấm lại điểm rủi ro đơn khung hình (`rescore_single_frame`) mà không nhảy mất ảnh đang sửa; hỗ trợ phản hồi `Confirm Defect`, `Mark Clean Pass`, `Mute Pattern` cập nhật hàng đợi tức thời. |
| **FR-07** | **Đồng bộ CVAT & Export** | Kết nối 2 chiều với CVAT (`Pull Job`, `Push Issues`) và xuất dữ liệu sạch ra 4 định dạng (`cvat_xml`, `bdd100k_json`, `yolo_zip`, `triage_csv`). |

### 1.2. Yêu cầu Phi Chức năng (Non-Functional Requirements)
- **Hiệu năng phản hồi:** Chấm lại đơn khung hình (`PUT /annotations`, `POST /smart-fix`) đạt mức `< 15–70 ms`; lưu cache tín hiệu `.joblib` để khởi động nhanh.
- **Tài nguyên triển khai:** Chạy ổn định trên gói Free Render (`0.1 CPU`, `512 MB RAM`) bằng gói thư viện nhẹ `requirements-render.txt` và `PYTHON_VERSION=3.10.14`.
- **An toàn dữ liệu:** Lưu toàn bộ thay đổi của Reviewer vào overlay `outputs/webapp_edits_{dataset_id}.json`, giữ nguyên dữ liệu gốc và có nút **Reset** khôi phục bất kỳ lúc nào.

---

## 2. Thiết kế Cấu trúc Dữ liệu (`src/schemas.py`)

| Dataclass | Trường chính | Ý nghĩa |
| :--- | :--- | :--- |
| **`BBoxAnnotation`** | `ann_id`, `category`, `bbox [x1,y1,x2,y2]`, `occluded`, `truncated` | Nhãn 2D chuẩn BDD100K/CVAT kèm 2 cờ thuộc tính che khuất & cắt mép. |
| **`ModelPrediction`** | `pred_id`, `category`, `bbox`, `confidence`, `class_probs`, `source ("full" \| "sahi")` | Dự đoán từ tổ hợp AI đa góc nhìn / cắt lát SAHI. |
| **`SceneAttributes`** | `weather`, `scene`, `timeofday`, `brightness`, `glare_ratio`, `blur_score`, `annotator_id`, `annotation_time_sec` | Thuộc tính bối cảnh & quang học dùng để phân 4 miền ánh sáng và hiệu chuẩn độ tin cậy. |
| **`FrameRecord`** | `image_id`, `cvat_frame`, `width (1280)`, `height (720)`, `image_path`, `scene_attrs`, `annotations`, `predictions` | Đơn vị khung hình hoàn chỉnh đưa vào hệ thống chấm điểm. |
| **`SuspectRegion`** | `issue_type`, `severity`, `risk_contribution`, `bbox_hint`, `annotation_id`, `target_class`, `pattern_key`, `message_vi` | Vùng nghi lỗi cụ thể gắn với `smart_fix` trên giao diện. |
| **`RankedFrameResult`** | `rank`, `image_id`, `cvat_frame`, `risk_score (0–100)`, `raw_prob`, `priority_tier`, `cvat_url`, `reasons` | Một dòng trong hàng đợi ưu tiên (`Priority Queue`). |

---

## 3. Thiết kế Chi tiết 7 Bộ Detector & Smart Fix (`configs/config.yaml` & `src/api/state.py`)

| STT | Mã Detector | Cơ chế & Ngưỡng Cấu hình | Hành động `1-Click Smart Fix` (`suggest_fix_for_reason`) |
| :-: | :--- | :--- | :--- |
| 1 | **`CLASS_CONFUSION`** | Ngưỡng hiệu chỉnh theo lớp & miền (`base_class_thresholds` + `weather_lighting_threshold_shift`), ưu tiên các cặp hay nhầm (`pedestrian↔rider`, `car↔truck`, `truck↔bus`, `traffic light↔traffic sign`). | `relabel`: Đổi `category` sang `target_class`. |
| 2 | **`MISSING_OBJECT`** | Tổ hợp `3-Arch WBF` + `2×2 SAHI` vượt ngưỡng miền nhưng không khớp box người (`matching_iou_threshold: 0.35`), nhân trọng số ADAS (`pedestrian: 2.2`, `rider: 2.1`, `car: 1.0`). | `add_box`: Chèn trực tiếp box thiếu từ `bbox_hint`. |
| 3 | **`GHOST_BOX`** | Box có diện tích `>= 220 px²`, không bị che/cắt mép nhưng không có đồng thuận AI xác nhận. | `delete_box`: Xóa hộp ma khỏi frame. |
| 4 | **`BOUNDARY_MISMATCH`** | Ghép 2 vòng `Hungarian` (*Sloppy-Box Recovery*) có `IoU` thấp hơn chuẩn từng lớp (`per_class_good_boundary_iou`: `0.48–0.62`) hoặc độ lệch `ContainmentGap`. | `snap_bbox`: Khớp viền box theo khung đồng thuận (hoặc chỉnh 8 chốt góc). |
| 5 | **`DUPLICATE_BOX`** | Hai box cùng nhóm (`[car, truck, bus, train]`...) chồng khít (`duplicate_iou_threshold: 0.72` hoặc `IoA >= 0.90` kèm `IoU >= 0.62`). | `delete_box`: Xóa box vẽ trùng. |
| 6 | **`OCCLUSION_CONFLICT`** | `Mask Union 200×200` đo diện tích bị che bởi vật thể tiền cảnh `>= 0.32` (`occlusion_overlap_ratio`) khi cờ `occluded = False`. | `set_occluded`: Bật `occluded = true`. |
| 7 | **`TRUNCATION_CONFLICT`** | Cạnh box chạm sát biên khung hình (`<= 4 px` / `0.3%` cạnh nhỏ nhất, diện tích tối thiểu `min_truncation_area_ratio: 0.00027`) khi cờ `truncated = False`. | `set_truncated`: Bật `truncated = true`. |

---

## 4. Thiết kế Mô hình Xếp hạng & Giao diện UX

### 4.1. Hybrid Meta-Ranker & Online Active Learning (`src/ranker/`)
- **Meta-Ranker (`meta_ranker.py`):** Tổ hợp Soft-Voting 3 nhánh (`HistGradientBoostingClassifier` độ sâu `3` & `4` + `_SignedLogLogisticClassifier` trên `45` đặc trưng `RANKER_FEATURE_COLS`), hiệu chuẩn theo từng tiểu miền qua `DomainRelativeRiskCalibrator`. Tự động chuyển sang `vision_model` (bỏ nhóm `tel_*`) khi dữ liệu thực tế không có đồng hồ bấm giờ.
- **Online Active Learning (`active_learning.py`):** Cập nhật hậu nghiệm `Beta-Binomial` cho từng `pattern_key` và hồi quy dư lượng `Ridge` khi Reviewer bấm `Confirm Defect` / `Mark Clean Pass` / `Mute Pattern`.

### 4.2. Thiết kế Trải nghiệm Workbench (`web/src/`)
- **Bố cục 3 màn hình (`AppSidebar.tsx`):**
  1. `Triage & Box Editor`: Thanh lọc trên cùng + Hàng đợi thu gọn (`Q`) + Khung ảnh `1280×720` (`BoundingBoxStage.tsx` hỗ trợ pan/zoom, vẽ box `N`, đối chiếu AI `M`) + Panel lỗi (`DefectActionPanel.tsx` với Hover-to-Zoom, Click-to-Lock và 3-Layer Crop Inspector/Lightbox).
  2. `Queue Data Table`: Bảng tổng hợp toàn bộ frame theo điểm rủi ro, hỗ trợ tìm kiếm & nhảy nhanh về Editor.
  3. `CVAT Sync & Upload`: Kéo thả upload `.xml`/`.json`/`.zip` và cấu hình đồng bộ 2 chiều với CVAT server.
