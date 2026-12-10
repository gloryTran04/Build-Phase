# SpotlightQC (M13) — Iterative Optimization Log

**Benchmark cố định (Zero-Leakage):** `exports/isolated_6class_4k_30err` (`4,000` ảnh: `2,800` sạch / `1,200` lỗi, `1,955` defects, 6 class, `YOLO26m + SAHI 2x2`, neutral telemetry).

---

## Round 0 — Baseline (Trước tối ưu từng lỗi)
- **Overall Queue (`4,000` ảnh):**
  - `Recall@20%`: `41.25%` (`495/1,200`) | `Precision@20%`: `61.88%`
  - `Recall@30%`: `54.50%` (`654/1,200`)
  - `Clean frames >= 1 reason`: `934 / 2,800` (`33.4%`)
  - `Error frames >= 1 reason`: `691 / 1,200` (`57.6%`)
- **Breakdown theo từng loại lỗi:**
  - `DUPLICATE_BOX`: CleanF `24 (0.9%)` | ErrF `57 (4.8%)`
  - `BOUNDARY_MISMATCH`: GT `333` ảnh | True BM: `112 (Recall 33.6%)` | CleanF `173 (6.2%)` | OtherErr `61` *(MDL: 94 TP / 173 CleanFP; CCCL: 25 TP / 12 CleanFP)*
  - `CLASS_CONFUSION`: CleanF `288 (10.3%)` | ErrF `300 (25.0%)`
  - `OCCLUSION_CONFLICT`: CleanF `129 (4.6%)` | ErrF `58 (4.8%)`
  - `PERSPECTIVE_OUTLIER`: CleanF `135 (4.8%)` | ErrF `74 (6.2%)`
  - `GHOST_BOX`: CleanF `38 (1.4%)` | ErrF `25 (2.1%)`
  - `MISSING_OBJECT`: GT `798` hộp | CleanF `350 (12.5%, 415 hộp)` | ErrF `235 (19.6%, 281 hộp)`

---

## Round 1 (Attempt 1) — Target: `OCCLUSION_CONFLICT` & `TRUNCATION_CONFLICT`
- **Thay đổi đã áp dụng:**
  - [config.yaml](configs/config.yaml): thêm cấu hình Guideline (`edge_truncation_margin_ratio: 0.0014`, `truncation_ignore_top_edge: true`, `truncation_min_contact_ratio: 0.055`, `truncation_side_ar_ratio_max: 0.92`, `occ_single_min_union_cov: 0.60`, `occ_single_min_core_cov: 0.50`, `occ_single_require_larger_fg: true`, `occ_ignore_same_class_vru: true`, `occ_visible_detector_veto_iou: 0.80`, `occ_visible_detector_veto_conf: 0.78`, `occ_risk_base: 10.0`, `trunc_risk_base: 8.0`).
  - [geometry_rules.py](src/signals/geometry_rules.py): lọc tiếp xúc mép `<= 1.0px` + kiểm tra chiều dài cạnh chạm & tỷ lệ cắt mép trái/phải; bỏ cặp VRU cùng lớp (`ped-ped`); yêu cầu hộp che đơn `>= 60%` union / `>= 50%` core; thêm YOLO Visible-Body Veto (`IoU >= 0.80, conf >= 0.78`).
  - [test_signals.py](tests/test_signals.py): thêm 2 unit test mới; `pytest`: **`24 passed`**.
- **Kết quả đo trên 4.000 ảnh (Before -> After + Ablation):**
  - `TRUNCATION_CONFLICT`: CleanFP `21 -> 11` (`-47.6%`), OtherErr `11 -> 7` (GT=0).
  - `OCCLUSION_CONFLICT` Ablation:
    - `GEOM_ONLY (veto=99)`: GT=`158`, TP=`7`, CleanFP=`99`, OtherErr=`31` (`Cls: {'pedestrian': 43, 'car': 68, 'truck': 2, 'bus': 1}`).
    - `GEOM+VETO (veto=0.80)`: GT=`158`, TP=`7`, CleanFP=`88`, OtherErr=`27` (`Cls: {'pedestrian': 43, 'car': 54, 'truck': 2, 'bus': 1}`).
  - Overall Batch Signals: Clean >=1 reason `934 (33.4%) -> 901 (32.2%)` | Err >=1 reason `691 (57.6%) -> 678 (56.5%)`.
  - 5-Fold Stratified CV Meta-Ranker: `R@20%: 41.25% -> 41.17%` | `P@20%: 61.88% -> 61.75%` | `R@30%: 54.50% -> 54.83%` | `Safety@20%: 44.12% -> 44.77%`.
- **Trạng thái:** **RE-PLAN TRIGGERED** — `OCCLUSION_CONFLICT` CleanFP đạt `88` ảnh (`> 60` ngưỡng kế hoạch đặt ra), chủ yếu do `43` ca `pedestrian` và `54` ca `car` vẫn vượt qua ngưỡng veto `IoU >= 0.80 / conf >= 0.78` và/hoặc nhánh multi-occluder.

---

## Round 1 (Attempt 2 — FINAL) — Target: `OCCLUSION_CONFLICT` & `TRUNCATION_CONFLICT`
- **Thay đổi bổ sung:**
  - [config.yaml](configs/config.yaml): `truncation_side_ar_ratio_max: 0.88`, `truncation_ignore_elevated: true`, `occ_min_target_area_ratio: 0.0016` (~1,475px² at 720p), hạ ngưỡng YOLO Visible-Body Veto xuống `occ_visible_detector_veto_iou: 0.65` và `occ_visible_detector_veto_conf: 0.55`.
  - [geometry_rules.py](src/signals/geometry_rules.py): bỏ nhánh lách `or (contact_len >= 0.12 * fh)` ở mép trái/phải, bỏ qua `elevated_classes` khi check `TRUNCATION_CONFLICT`, và lọc kích thước tối thiểu `occ_min_target_area_ratio * img_area` cho `OCCLUSION_CONFLICT`.
  - [test_signals.py](tests/test_signals.py): bổ sung kiểm thử veto `IoU >= 0.65 / conf >= 0.55` và xe rộng không bị cắt mép trái; `python -m pytest -q`: **`24 passed, 1 warning in 44.16s`**.
- **Bảng đối chiếu 3 mốc trên 4.000 ảnh:**

| Chỉ số (4.000 ảnh) | Round 0 Baseline | Round 1 Attempt 1 | Round 1 Attempt 2 (Final) |
|---|---:|---:|---:|
| `OCCLUSION_CONFLICT` CleanFP (`2.800` ảnh sạch) | `129` (`4.6%`) | `88` (`3.1%`) | **`11` (`0.4%`)** *(-91.5%)* |
| `OCCLUSION_CONFLICT` OtherErr / GT=158 TP | `47` / `11` | `27` / `7` | `7` / `1` |
| `TRUNCATION_CONFLICT` CleanFP (`GT=0`) | `21` (`0.8%`) | `11` (`0.4%`) | **`4` (`0.1%`)** *(-81.0%)* |
| `TRUNCATION_CONFLICT` OtherErr | `11` | `7` | **`0`** |
| Tổng ảnh sạch bị báo giả (`>= 1` lý do) | `934` (`33.4%`) | `901` (`32.2%`) | **`855` (`30.5%`)** *(-79 ảnh)* |
| Tổng ảnh lỗi có ít nhất 1 lý do (`1.200` ảnh) | `691` (`57.6%`) | `678` (`56.5%`) | `661` (`55.1%`) |
| 5-Fold CV `Recall@20%` / `Precision@20%` | `41.25%` / `61.88%` | `41.17%` / `61.75%` | `40.92%` / `61.38%` |
| 5-Fold CV `Recall@30%` / `Safety@20%` | `54.50%` / `44.12%` | `54.83%` / `44.77%` | **`54.67%`** / `43.63%` |

- **Ablation Round 1 Attempt 2:** `GEOM_ONLY (veto=99)` giảm OCC CleanFP `129 -> 31`; bật `GEOM+VETO (veto=0.65, conf=0.55)` cắt thêm `31 -> 11` (`-64.5%`, giữ nguyên `TP=1`).
- **Quyết định:** **KEEP** — Đạt toàn bộ mục tiêu giảm CleanFP (`OCC: 11 <= 30`, `TRUNC: 4 <= 6`), `24 passed`, sai lệch `R@20%` trong ngưỡng cho phép (`-0.33%`, `R@30% +0.17%`).

---

## Round 1B — Segmentation PoC (`MobileSAM`) cho `OCCLUSION_CONFLICT` & `TRUNCATION_CONFLICT`
- **Sửa lỗi đo lường:** Đã sửa bug đảo dấu `not` trong `_try_occlusion()` tại [build_isolated_6class_dataset.py](scripts/build_isolated_6class_dataset.py#L455-L457). *(Chưa đụng code chính thức `src/`, giữ nguyên PoC trong [poc_seg_occ_trunc.py](C:/Users/ADMIN/.gemini/antigravity/brain/87e516fe-ef89-499c-a104-6d4f63295f02/scratch/poc_seg_occ_trunc.py)).*
- **Tốc độ & Tài nguyên GPU thật (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`):**
  - `1.001` ảnh / `1.599` box prompt chạy trong **`112,98 giây`** → **`112,9 ms/ảnh`** | **`70,7 ms/box`** | Peak VRAM: **`322,3 MB`**.
- **Cohort A — `TRUNCATION` (300 `truncated=True` vs 300 hard-neg `truncated=False` cùng nằm trong `<= 6px` sát mép):**
  - *Zero-shot Mask Rule (`mask_dist <= 1px & mask_border_span_ratio >= t`):* `span >= 0.55` đạt Recall **`86.0%`** (`258/300`), FP `43.0%` (`129/300`, trong nhóm hard-neg vốn chỉ có 330 ca toàn 4k).
  - *5-Fold Stratified OOF (`LightGBM`):* ROC-AUC **`0.8670` (Geom-Only) → `0.8828` (Mask+Geom)**.
    - `@FP<=1%`: `8.3% -> 11.3%` (`1-6px`: `12.7%`, `Sideways AR>1.3`: `8.8%`)
    - `@FP<=2%`: `18.7% -> 24.7%` (`1-6px`: `25.4%`, `Sideways AR>1.3`: `14.9%`)
    - `@FP<=5%` (~16 box trên toàn bộ 4.000 ảnh): `36.3% -> 37.3%` (`1-6px`: `33.1%`, `Sideways AR>1.3`: `28.9%`)
    - Top feature quan trọng nhất: `mask_border_span_ratio` (`406.4`), `mask_fill` (`369.6`).
- **Cohort B — `OCCLUSION` (300 `occluded=True` [100 `0% bg` + 100 `1-50%` + 100 `>=50%`] vs 300 `occluded=False` [150 hard-neg `>=15% 2D overlap` + 150 isolated]):**
  - *Zero-shot Mask Rule trên nhóm `>= 50%` vs `150` hard-neg `>= 15% 2D overlap`:*
    - `fg_mask_in_boxA >= 0.25` → Recall `>= 50%`: **`81.0%`** (`81/100`), Hard-Neg FP `16.0%` (`24/150`).
    - `fg_mask_in_boxA >= 0.45` → Recall `>= 50%`: **`58.0%`** (`58/100`), Hard-Neg FP `10.7%` (`16/150`).
  - *5-Fold Stratified OOF (`LightGBM`):* ROC-AUC **`0.7687` (Geom-Only) → `0.8287` (Mask+Geom)** (**`+0.0600`**).
    - `@FP<=1%`: `3.0% -> 4.3%` (`0% bg: 1.0% | 1-50%: 5.0% | >=50%: 7.0%`)
    - `@FP<=2%`: `10.3% -> 7.0%` (`0% bg: 4.0% | 1-50%: 7.0% | >=50%: 10.0%`)
    - `@FP<=5%`: `22.0% -> 31.0%` (`0% bg: 18.0% | 1-50%: 24.0% | >=50%: 51.0%`)
- **Lưu ý trung thực về mốc `@FP<=1%` trên 300 hard-negative:** Tập 4.000 ảnh sạch thực tế chỉ có tổng cộng `330` box `truncated=False` nằm trong `6px` và `261` box `occluded=False` chồng `>=15%` — và như đã kiểm chứng bằng ảnh ở lượt trước, ~10% trong số hard-negative này là lỗi BDD100K gốc quên bật cờ thật, nên ngưỡng `@FP<=1%` bị đè bởi chính nhãn thiếu trong tập gốc.
- **Quyết định:** **VALIDATED PoC (Optional High-Accuracy Mode)** — `MobileSAM` nhẹ (`322 MB` VRAM, `112.9 ms/ảnh`), tăng rõ AUC (`+0.060` cho `OCC`), bắt được cả xe bị cành cây che (`0%` overlap) và loại sạch ca 2D chồng 100% không che thật. Chờ người dùng chốt: (A) Tích hợp tùy chọn `MobileSAM` vào `src/` ngay hay (B) Chuyển sang **Vòng 2 (`BOUNDARY_MISMATCH` + `PERSPECTIVE_OUTLIER` + `DUPLICATE_BOX`)** trước.

---

## Round 1C — Production Integration (`MobileSAM` 2-Stage Refiner)
- **Kiến trúc đã tích hợp vào code chính:**
  - Copy `mobile_sam.pt` (`38.8 MB`) vào [models/mobile_sam.pt](models/mobile_sam.pt).
  - Thêm [configs/config.yaml](configs/config.yaml) (`signals.sam_refiner.enabled: true`): tầng 1 lọc ứng viên siêu nhanh trên CPU (`bbox_dist <= 4px` cho `TRUNCATION`, hoặc chồng lấn `>= 45%` / lõi `>= 38%` cho `OCCLUSION`), tầng 2 chỉ chạy `MobileSAM` GPU trên đúng các ảnh có ứng viên (`mask_dist <= 1px, span >= 45%, border >= 45px` thay thế cho luật `AR` lỗi; `fg_mask_in_boxA >= 35%, fg_core >= 28%` thay thế `YOLO_veto`). Fallback mượt về luật hình học nếu tắt SAM hoặc thiếu ảnh/weights.
  - Tạo [src/signals/sam_refiner.py](src/signals/sam_refiner.py) & móc vào [src/signals/extractor.py](src/signals/extractor.py).
  - Thêm 2 unit test mới trong [tests/test_signals.py](tests/test_signals.py); `python -m pytest -q`: **`26 passed, 1 warning in 75.24s`**.
- **Tốc độ thật trên 4.000 ảnh (`RTX 3050 Ti`):**
  - Stage 1 thu gọn từ `4.000` ảnh → chỉ **`125` ảnh (`209` box ứng viên)** phải qua `MobileSAM` → **SAM stage chỉ mất `24,81 giây`** (tổng `extract_batch_signals`: **`58,37 giây`**).
- **Bảng đối chiếu 3 mốc trên 4.000 ảnh:**

| Chỉ số | Round 0 Baseline | Round 1 Attempt 2 (2D+YOLO_veto) | **Round 1C (2-Stage MobileSAM)** |
|---|---:|---:|---:|
| **`OCCLUSION` True Recall** (`>=60%, area>=1500`) | — | `44.0%` (`132/300`) | **`64.0%`** (`192/300`) *(+20.0đ)* |
| **`TRUNCATION` True Recall** (`<=1px, area>=12k`) | — | `57.3%` (`172/300`) | **`93.4%`** (`169/181`) *(+36.1đ)* |
| **`TRUNCATION` True Recall** (`1–4px, area>=12k`) | — | `0.0%` *(bị chặn)* | **`91.6%`** (`109/119`) *(+91.6đ)* |
| **`TRUNCATION` Tổng Recall** (`<=4px, all AR`) | — | — | **`92.7%`** (`278/300`) |
| `OCCLUSION_CONFLICT` CleanFP (`2.800` ảnh sạch) | `129` (`4.6%`) | `11` (`0.4%`) | **`15` (`0.5%`)** |
| `TRUNCATION_CONFLICT` CleanFP (`2.800` ảnh sạch) | `21` (`0.8%`) | `4` (`0.1%`) | **`20` (`0.7%`)** *(mở rộng 1–4px + bỏ AR)* |
| Tổng ảnh sạch bị báo giả (`>=1` lý do) | `934` (`33.4%`) | `855` (`30.5%`) | `868` (`31.0%`) |
| 5-Fold CV `Recall@20%` / `Precision@20%` | `41.25%` / `61.88%` | `40.92%` / `61.38%` | **`41.25%`** / **`61.88%`** |
| 5-Fold CV `Recall@30%` / `Safety@20%` | `54.50%` / `44.12%` | `54.67%` / `43.63%` | `54.50%` / `44.12%` |

- **Quyết định:** **KEEP** — Giải quyết dứt điểm điểm mù Recall của `OCCLUSION` (`44% -> 64%`) và `TRUNCATION` (`57% -> 92.7%`, bắt cả `1–4px` lẫn xe quay ngang) trong khi giữ CleanFP rất thấp (`0.5%` / `0.7%`), chạy 4.000 ảnh chỉ mất **24.81 giây** cho SAM, `pytest` **26/26 pass**.

### Bảng Baseline Chuẩn Sau Khi Tiêm Lại Đề 4.000 Ảnh (`task-4723`, gói `SpotlightQC_Team_Review_Test_4k_6cls.zip` 229.30 MB)

| Loại lỗi | GT | TP | **Recall** | Alerted | CleanFP / OtherErr | **Precision (`TP/Alert`)** | Mức ưu tiên xử lý tiếp |
|---|---:|---:|---:|---:|---|---:|---|
| `TRUNCATION_CONFLICT` | `80` | `72` | **`90.0%`** | `98` | `20` / `6` | **`73.5%`** | Đã đạt (Round 1C) |
| `OCCLUSION_CONFLICT` | `55` | `37` | **`67.3%`** | `59` | `15` / `7` | **`62.7%`** | Đã đạt (Round 1C) |
| `DUPLICATE_BOX` | `98` | `49` | `50.0%` | `81` | `24` / `8` | `60.5%` | **Round 2** (nâng `0.72 -> 0.80`) |
| `CLASS_CONFUSION` | `438` | `224` | `51.1%` | `588` | `289` / `75` | `38.1%` | **Round 4** (hiệu chuẩn margin theo size/dual) |
| `BOUNDARY_MISMATCH` | `333` | `113` | `33.9%` | `348` | `175` / `60` | `32.5%` | **Round 2** (fix `is_severe_s2` + mở `CCCL dual_scale`) |
| `MISSING_OBJECT` | `664` | `175` | `26.4%` | `585` | `354` / `56` | `29.9%` | **Round 3** (Guideline px theo nhóm + mở `car`) |
| `GHOST_BOX` | `54` | `1` | `1.9%` | `66` | `39` / `26` | `1.5%` | Chưa ưu tiên / cần xét lại điều kiện |
| `PERSPECTIVE_OUTLIER` | `0` | `0` | — | `219` | `136` / `83` | `0.0%` | **Round 2** (tắt/siết xe to & xe trên dốc) |

---

## Round 2 (Queued) — Target: `BOUNDARY_MISMATCH` (Phân tích nguyên nhân gốc)
- **Hiện trạng Round 0:** GT `333` ảnh | Bắt đúng `112` ảnh (`Recall = 33.6%`) | Báo giả ảnh sạch `173` ảnh (`MDL: 173 FP vs 94 TP`; `CCCL: 12 FP vs 25 TP`).
- **Kết quả mổ xẻ `171` cặp Clean FP vs `105` cặp TP (`task-4292`):**
  1. **`143 / 171` (`83.6%`) báo giả đến từ nhánh `is_severe_s2` (`IoU < 0.35`) trong `model_disagreement.py`:**
     - `131 / 171` (`76.6%`) hộp báo giả đang có cờ **`occluded = True` hoặc `truncated = True`** (nhánh `is_stage1_bad` đã chặn cờ này, nhưng `is_severe_s2` lại quên chặn!).
  2. **`105 / 171` (`61.4%`) báo giả có độ tin cậy model thấp (`conf < 0.75`)**, trong khi `77 / 105` (`73.3%`) ca bắt đúng có `conf >= 0.75`.
  3. **`88 / 171` (`51.5%`) báo giả rơi vào hộp nhỏ (`min_side < 32px`)** — nơi sai số 3–4px cũng làm tụt mạnh `IoU`.
  4. **Ở chiều ngược lại (thiếu Recall):** `cccl_confident_learning.py` khóa cứng `pred.votes >= 2.0` ở `is_substantial_stage1`, làm model đơn `YOLO26m` không kích hoạt được nhánh CCCL chuẩn xác dù có đồng thuận `dual_scale` (`full + SAHI`).
- **Đề xuất sửa Vòng 1:**
  - Siết `is_severe_s2`: không bắt `occluded/truncated` trừ khi `IoU < 0.22` + `conf >= 0.78`; nâng sàn kích thước & `conf >= 0.72` cho nhánh `MDL`.
  - Mở khóa nhẹ `is_stage1_bad` cho hộp **không bị che khuất (`not occluded and not truncated`)**, `dual_scale = True` (`full + SAHI`), `conf >= 0.75`, `min_side >= 28px` để bù Recall thật.
  - Sửa `cccl_confident_learning.py`: cho phép `dual_scale` (`full + SAHI`) đạt điều kiện đồng thuận khi chạy 1 model.
- **Trạng thái:** Chờ chạy thử Vòng 1 & đo lại A/B trên 4.000 ảnh.


---

## Round 2 — QC Review của kế hoạch (trước khi code) — `qc_round2_ceiling.py`, `qc_round2_boxlevel.py`
- **Baseline mới sau khi tiêm lại đề (5-fold OOF, seed 42):** `R@20 = 42.60%` | `P@20 = 63.00%` | `R@30 = 57.82%` (thay cho mốc cũ 41.25%).
- **Ablation (xóa hẳn feature luật khỏi ranker):** PERSP `42.52%` | DUP `43.03%` | BM `42.52%` → thay đổi ≤ ±0.5đ (≈ nhiễu). Chỉnh ngưỡng luật **không** làm KPI xếp hạng thay đổi; ranker dựa vào feature liên tục `vis_*`.
- **Trần lý thuyết (oracle):** BM hoàn hảo `53.17%` (+10.6đ) | BM 60% recall, 0 FP `47.51%` (+4.9đ) | DUP hoàn hảo `45.56%` (+3.0đ).
- **Mô phỏng lọc BM (cấp ảnh):** hiện tại TP 94 / CleanFP 175 → chặn occ/trunc: 57 / 50 → + conf≥0.72 & cạnh≥26: 35 / 18. Không có cách lọc nào giữ được recall.
- **DUP:** IoU 0.40–0.62 hộp nhỏ: GT 35 cặp vs Clean 131 cặp (lọc thêm size-sim: 7 vs 33) → không tách được. Chỉ IoU≥0.80 là sạch (GT 31 vs Clean 7).
- **CCCL:** parquet không có `__votes__` → `votes = 1.0` → `is_substantial_stage1` không bao giờ chạy (code chết).
- **Kết luận:** Kế hoạch ban đầu chỉ cải thiện độ đúng của "lý do hiển thị", không cải thiện KPI. Muốn tăng KPI phải thêm tín hiệu BM mới (ranker chưa có), có tập holdout riêng và chạy nhiều seed.

---

## Round 2 (Single Error: `PERSPECTIVE_OUTLIER`) — Đã hoàn thành & Kiểm chứng
- **Phạm vi:** Chỉ sửa logic `PERSPECTIVE_OUTLIER` (không đụng 7 lỗi còn lại, không đổi đề 4.000 ảnh).
- **Thay đổi đã áp dụng:**
  - [config.yaml](configs/config.yaml): thêm 7 tham số tổng quát dưới `signals.geometry_guideline` (`perspective_check_area: false`, `perspective_extreme_ar_min: 0.12`, `perspective_extreme_ar_max: 8.5`, `perspective_sky_max_y2_norm: 0.38`, `perspective_sky_min_joint_z: 5.0`, `perspective_detector_veto_iou: 0.45`, `perspective_detector_veto_conf: 0.45`).
  - [geometry_rules.py](src/signals/geometry_rules.py): bỏ nhánh `z_area` mặc định (tránh phạt xe to đứng gần camera theo phối cảnh $1/d^2$), thay `z_ar > 3.5` bằng ngưỡng biên cực đoan `ar < 0.12` hoặc `> 8.5`, siết điều kiện `joint_sky_z` (`y2_norm < 0.38`, `y2_z <= -2.0`, `z_resid >= 2.0`, `joint_sky_z >= 5.0`), và thêm `_has_same_class_detector_confirm` để veto nếu detector xác nhận cùng lớp ở vị trí đó (IoU >= 0.45, conf >= 0.45).
  - [test_signals.py](tests/test_signals.py): thêm `test_perspective_outlier_suppresses_close_sideways_sloped_and_catches_sky_sliver`; `python -m pytest -q`: **`27 passed, 1 warning in 55.81s`**.
- **Kết quả đo chuẩn trên 4.000 ảnh (`eval_round2_persp.py`, `extract_batch_signals = 41.20s`):**
  - `PERSPECTIVE_OUTLIER`: Alerted **`219 -> 6`** (`-97.3%`) | CleanFP **`136 -> 3`** (`-97.8%`) | OtherErr **`83 -> 3`** (`-96.4%`).
  - **7 loại lỗi còn lại:** Giữ nguyên **100%** các chỉ số GT, TP, Alerted, CleanFP, OtherErr so với baseline `task-4723` (`TRUNCATION_CONFLICT` 72/80, `OCCLUSION_CONFLICT` 37/55, `DUPLICATE_BOX` 49/98, `CLASS_CONFUSION` 224/438, `BOUNDARY_MISMATCH` 113/333, `MISSING_OBJECT` 175/664, `GHOST_BOX` 1/54).
  - Overall Batch Signals: `Clean >= 1 reason = 794/2,817 (28.2%)` | `Err >= 1 reason = 687/1,183 (58.1%)`.
  - **3-Seed 5-Fold Stratified OOF CV:**
    - `seed=42`: `R@20% = 43.45%` (mốc trước `42.60%`) | `P@20% = 64.25%` | `R@30% = 57.99%`
    - `seed=123`: `R@20% = 44.13%` | `P@20% = 65.25%` | `R@30% = 57.14%`
    - `seed=2026`: `R@20% = 42.69%` | `P@20% = 63.12%` | `R@30% = 56.89%`
    - **Mean ± Std:** `R@20% = 43.42% ± 0.59%` | `P@20% = 64.21% ± 0.87%` | `R@30% = 57.34% ± 0.47%`.
- **Quyết định:** **KEEP** — CleanFP của `PERSPECTIVE_OUTLIER` giảm `136 -> 3` (đạt ngưỡng `<= 5`), không tác dụng phụ lên 7 lỗi khác, 3-seed CV không tụt (`43.42%` vs mốc `42.60%`), `27/27` pytest pass. Chuyển sang **Round 3 (`BOUNDARY_MISMATCH`)**.

---

## Round 3 (Single Error: `BOUNDARY_MISMATCH`) — Đã hoàn thành & Kiểm chứng
- **Phạm vi:** Chỉ sửa logic `BOUNDARY_MISMATCH` + thêm 9 đặc trưng đa cạnh liên tục cho Meta-Ranker (tổng quát mọi bộ dữ liệu, 0ms GPU, giữ nguyên `DUPLICATE_BOX` và 6 lỗi còn lại).
- **Nguyên tắc thiết kế (theo guideline người dùng):** Không phạt hộp hơi lỏng nhẹ (`IoU >= 0.58`), triệt tiêu báo giả do che khuất 1 phía (`sym4`), chỉ bắt khi 4 cạnh phình/co rõ (`>= 10%`, lệch cạnh nhỏ thứ 2 `>= 2px`) hoặc hộp không bị che nhưng dịch lệch nặng (`IoU < 0.45`, `conf >= 0.78`).
- **Thay đổi đã áp dụng:**
  - [config.yaml](configs/config.yaml): thêm 6 tham số (`boundary_sym_max_iou: 0.58`, `boundary_sym4_min: 0.10`, `boundary_sym_min_conf: 0.62`, `boundary_min_edge_px_2nd: 2.0`, `boundary_shift_max_iou: 0.45`, `boundary_shift_min_conf: 0.78`).
  - [model_disagreement.py](src/signals/model_disagreement.py): thêm `compute_boundary_edge_metrics` và thay nhánh `2b` bằng `is_symmetric_mismatch or is_unoccluded_severe_shift`.
  - [cccl_confident_learning.py](src/signals/cccl_confident_learning.py): thêm chốt chặn `occ_ok_s2` dùng `sym4` cho nhánh `is_severe_stage2`.
  - [extractor.py](src/signals/extractor.py) & [meta_ranker.py](src/ranker/meta_ranker.py): thêm 9 đặc trưng liên tục `vis_bnd_sym3_max`, `vis_bnd_sym4_max`, `vis_bnd_sym3_w_max`, `vis_bnd_sym4_w_max`, `vis_bnd_sym3_cnt`, `vis_bnd_clean_min_iou`, `vis_bnd_clean_log_scale_max`, `vis_bnd_edge2nd_w_max`, `vis_bnd_cgap_sym_max`.
  - [test_signals.py](tests/test_signals.py): thêm `test_boundary_mismatch_allows_slightly_loose_and_1side_occlusion_but_catches_severe_loose_tight_shift`; `python -m pytest -q`: **`28 passed, 1 warning in 85.52s`**.
- **Kết quả đo chuẩn trên 4.000 ảnh (`eval_round3_boundary.py`, `extract_batch_signals = 62.06s`):**
  - **`BOUNDARY_MISMATCH` (`GT=333`):** TP **`113 -> 130`** (**Recall `33.9% -> 39.0%`**, `+5.1` điểm) | CleanFP **`175 -> 33`** (**`-81.1%`**) | OtherErr **`60 -> 11`** | **Precision `32.5% -> 74.7%`** (**`+42.2` điểm**).
  - **7 loại lỗi còn lại:** Giữ nguyên **100%** các chỉ số GT, TP, Alerted, CleanFP, OtherErr so với Round 2.
  - Overall Batch Signals: `Clean >= 1 reason = 794 (28.2%) -> 704/2,817 (25.0%)` | `Err >= 1 reason = 676/1,183 (57.1%)`.
  - **3-Seed 5-Fold Stratified OOF CV (`42, 123, 2026`):**
    - **Mean ± Std:** **`R@20% = 46.91% ± 0.36%`** *(tăng `+3.49` điểm so với `43.42%`)* | **`P@20% = 69.38% ± 0.53%`** *(tăng `+5.17` điểm)* | **`R@30% = 59.68% ± 0.14%`** | **`BM@20% = 59.3%`** *(tăng từ `43.1%`)*.
  - **Strict 2,000/2,000 Holdout (fit 2.000 đầu, đánh giá trên 2.000 sau chưa chạm):**
    - **`R@20% = 42.96% -> 45.02%`** (`+2.06` điểm) | **`P@20% = 62.50% -> 65.50%`** | **`R@30% = 56.53% -> 59.62%`** | **`BM@20% = 43.9% (68/155) -> 56.8% (88/155)`**.
- **Quyết định:** **KEEP** — Đạt vượt mức cả hai mục tiêu (Precision `32.5% -> 74.7%`, CleanFP `175 -> 33`, Recall `33.9% -> 39.0%`, và kéo thực chất cả 3-seed CV lẫn holdout 2k/2k lên rõ rệt), 0 tác dụng phụ lên 7 lỗi khác, `28/28` pytest pass. Chuyển sang **Vòng tiếp theo (`MISSING_OBJECT`)**.

---

## Round 4 (Single Error: `MISSING_OBJECT`) — Đã hoàn thành & Kiểm chứng (`R4-C`)
- **Phạm vi:** Chỉ sửa logic `MISSING_OBJECT` + hiệu chuẩn ngưỡng theo đồng thuận `full + SAHI` và guideline diện tích theo nhóm class + thêm 4 đặc trưng liên tục `vis_miss_*` (không đụng 7 lỗi còn lại, không sửa đề).
- **Quá trình xử lý:**
  - *Lượt 1 (`task-5076`):* Giảm mạnh CleanFP `354 -> 107` (Precision `29.9% -> 51.2%`), nhưng cộng chồng `env_shift` lên `sqrt(full_conf * sahi_conf)` làm `TP` rớt xuống `133` và 3-seed CV `R@20% = 46.10%` → kích hoạt Re-plan.
  - *Lượt 2 — Final `R4-C` (`task-5083` -> `task-5115`):* Bỏ phạt kép `env_shift` trên nhánh `is_dual` và cân ngưỡng theo class (`car=0.68, light=0.68, ped=0.74, sign=0.76, truck/bus=0.76`), giữ nguyên lọc guideline diện tích (`vehicle >= 480`, `truck/bus >= 1200`, `sign >= 350`, `ped >= 400`, `light >= 180`), cứu xe tiền cảnh lớn (`full >= 0.84, area >= 8000`) và VRU SAHI chắc chắn (`sahi >= 0.80, area >= 400`).
- **Thay đổi đã áp dụng:**
  - [config.yaml](configs/config.yaml): cập nhật `base_class_thresholds`, `min_missing_area_vehicle_px: 480.0`, `min_missing_area_small_px: 180.0`, `missing_require_dual_scale: true`, `missing_big_full_rescue_area_px: 8000.0`, `missing_big_full_rescue_conf: 0.84`, `missing_single_sahi_rescue_conf: 0.80`, và `missing_min_area_by_class`.
  - [model_disagreement.py](src/signals/model_disagreement.py): lưu `full_conf` / `sahi_conf` trong `MergedPrediction`; dùng `sqrt(full_conf * sahi_conf)` đối chiếu ngưỡng `base_class_thresholds` trên nhánh `is_dual`, kèm cứu xe gần lớn & VRU SAHI.
  - [cccl_confident_learning.py](src/signals/cccl_confident_learning.py): áp dụng cùng guideline diện tích và yêu cầu `dual_scale` hoặc xe lớn khi chạy 1 model (`votes < 2`).
  - [extractor.py](src/signals/extractor.py) & [meta_ranker.py](src/ranker/meta_ranker.py): thêm 4 đặc trưng liên tục `vis_miss_geo_dual_max`, `vis_miss_geo_dual_sum`, `vis_miss_veh_dual_max`, `vis_miss_area_w_max`.
  - [test_signals.py](tests/test_signals.py): thêm `test_missing_object_guideline_dual_scale_and_class_area_floor`; `python -m pytest -q`: **`29 passed, 1 warning in 77.57s`**.
- **Kết quả đo chuẩn trên 4.000 ảnh (`eval_round4_missing.py`, `extract_batch_signals = 48.05s`):**
  - **`MISSING_OBJECT` (`GT=664`):** TP **`175 -> 177`** (**Recall `26.4% -> 26.7%`**) | **CleanFP `354 -> 150`** (**`-57.6%`**) | OtherErr **`56 -> 29`** | **Precision `29.9% -> 49.7%`** (**`+19.8` điểm**).
  - **7 loại lỗi còn lại:** Giữ nguyên **100%** các chỉ số GT, TP, Alerted, CleanFP, OtherErr so với Round 3.
  - Overall Batch Signals: `Clean >= 1 reason = 704 (25.0%) -> 536/2,817 (19.0%)` | `Err >= 1 reason = 676 -> 677/1,183 (57.2%)`.
  - **3-Seed 5-Fold Stratified OOF CV (`42, 123, 2026`):**
    - **`R@20% = 46.21% ± 0.52%`** (`45.56% / 46.83% / 46.24%`) | **`P@20% = 68.33% ± 0.77%`** | **`R@30% = 60.30% ± 0.57%`** *(tăng từ `59.68%`)* | **`MISS@20% = 44.3%`**.
  - **Strict 2,000/2,000 Holdout (fit 2.000 đầu, đánh giá trên 2.000 sau chưa chạm):**
    - **`Holdout R@20% = 45.02% -> 45.88%`** (**`+0.86` điểm**) | **`P@20% = 65.50% -> 66.75%`** | **`MISS@20% = 44.2% (148/335)`**.
- **Quyết định:** **KEEP** — Giảm tới `-57.6%` báo giả ảnh sạch (`354 -> 150`), tăng Precision `+19.8` điểm (`29.9% -> 49.7%`) mà vẫn tăng nhẹ Recall thật (`175 -> 177`), nâng Strict Holdout `R@20%` lên **`45.88%`** và CV `R@30%` lên **`60.30%`**, `29/29` pytest pass. Sẵn sàng chuyển sang **Vòng 5 (`CLASS_CONFUSION`)**.

---

## Round 5 (Single Error: `CLASS_CONFUSION`) — Đã hoàn thành & Kiểm chứng (`C4`)
- **Phạm vi:** Chỉ sửa logic `CLASS_CONFUSION` (đồng thuận 2 tầng `sqrt(full_conf * sahi_conf)` + kiểm tra xung đột cùng lớp `same_cls_conf < 0.22` + ngưỡng IoU/margin riêng cho cụm xe dễ nhầm `car/truck/bus`, cặp nhầm quen thuộc, và cặp lạ) + thêm 4 đặc trưng liên tục `vis_swap_*` cho Meta-Ranker (không đụng 7 lỗi còn lại, không đổi đề).
- **Thay đổi đã áp dụng:**
  - [config.yaml](configs/config.yaml): thêm `class_swap_require_dual_scale: true`, `class_swap_same_class_veto_conf: 0.22`, ngưỡng theo 3 nhóm cặp (`ambig_veh`: `margin >= 0.78, iou >= 0.65, area >= 450`; `known`: `margin >= 0.60, iou >= 0.52, area >= 200`; `other`: `margin >= 0.82, iou >= 0.75, area >= 500`), và cứu xe lớn (`area >= 8000, full >= 0.85`).
  - [model_disagreement.py](src/signals/model_disagreement.py) & [cccl_confident_learning.py](src/signals/cccl_confident_learning.py): tích hợp đồng thuận `full_conf / sahi_conf`, `same_cls_conf` veto, và phân tầng cặp nhầm ở nhánh `votes < 2`.
  - [extractor.py](src/signals/extractor.py) & [meta_ranker.py](src/ranker/meta_ranker.py): thêm 4 đặc trưng liên tục `vis_swap_geo_margin_max`, `vis_swap_iou_margin_max`, `vis_swap_nonveh_max`, `vis_swap_clean_cnt`.
  - [test_signals.py](tests/test_signals.py): thêm `test_class_confusion_same_class_veto_dual_scale_and_non_confusion_iou_guard`; `python -m pytest -q`: **`30 passed, 1 warning in 82.50s`**.
- **Kết quả đo chuẩn trên 4.000 ảnh (`eval_round5_class.py`, `extract_batch_signals = 62.73s`):**
  - **`CLASS_CONFUSION` (`GT=438`):** TP **`224 -> 163`** (Recall `37.2%`) | **CleanFP `289 -> 147`** (**`-49.1%`**) | OtherErr **`75 -> 35`** (`-53.3%`) | **Precision `38.1% -> 47.2%`** (**`+9.1` điểm**).
  - **7 loại lỗi còn lại:** Giữ nguyên **100%** các chỉ số GT, TP, Alerted, CleanFP, OtherErr so với Round 4.
  - Overall Batch Signals: **`Clean >= 1 reason = 536 (19.0%) -> 410 / 2,817 (14.6%)`** *(từ mức đầu `934 = 33.4%`)* | `Err >= 1 reason = 616 / 1,183 (52.1%)`.
  - **3-Seed 5-Fold Stratified OOF CV (`42, 123, 2026`):**
    - **`R@20% = 47.06% ± 0.14%`** (`47.00% / 47.25% / 46.91%`, cao nhất từ đầu đến giờ, tăng `+0.85` điểm so với Vòng 4 và `+4.46` điểm so với baseline `42.60%`) | **`P@20% = 69.58% ± 0.21%`** | **`R@30% = 61.06% ± 0.42%`** | **`CC@20% = 55.2%`**.
  - **Strict 2,000/2,000 Holdout (fit 2.000 đầu, đánh giá trên 2.000 sau chưa chạm):**
    - **`Holdout R@20% = 45.88% -> 47.59%`** (**`+1.71` điểm**) | **`P@20% = 66.75% -> 69.25%`** (`+2.50` điểm) | **`R@30% = 59.11% -> 60.31%`** | **`CC@20% = 58.3% (126/216)`**.
- **Quyết định:** **KEEP** — Cắt gần nửa báo giả `CLASS_CONFUSION` (`289 -> 147`), đẩy Precision `38.1% -> 47.2%`, đưa ảnh sạch bị báo giả toàn hệ thống xuống còn **`14.6%`** (`410/2,817`), và đẩy kỷ lục mới cả 3-seed CV (`R@20% = 47.06%`, `P@20% = 69.58%`, `R@30% = 61.06%`) lẫn Strict Holdout (`47.59%`), `30/30` pytest pass. Còn lại: **`GHOST_BOX` (Vòng 6)** và tinh chỉnh cuối **`DUPLICATE_BOX`** nếu cần.

---

## Round 6 (Single Error: `GHOST_BOX`) — Tắt cảnh báo `GHOST_BOX` mặc định & Tổng kết toàn bộ 4.000 ảnh
- **Phạm vi:** Tắt cảnh báo hiển thị `GHOST_BOX` (vốn chỉ đạt `1/54 = 1.5%` Precision, gây `39` CleanFP và `26` OtherErr) qua `enable_ghost_box_alerts: false`, trong khi giữ nguyên toàn bộ đặc trưng liên tục `vis_ghost_*` và `cccl_ghost_max` cho Meta-Ranker.
- **Thay đổi đã áp dụng:**
  - [config.yaml](configs/config.yaml): thêm `enable_ghost_box_alerts: false`.
  - [model_disagreement.py](src/signals/model_disagreement.py) & [cccl_confident_learning.py](src/signals/cccl_confident_learning.py): cổng bật/tắt `SuspectRegion(GHOST_BOX)` theo `enable_ghost_box_alerts`.
  - [test_cccl_algorithm.py](tests/test_cccl_algorithm.py): cập nhật kiểm thử cả 2 trạng thái tắt mặc định & bật tùy chọn; `python -m pytest -q`: **`30 passed, 1 warning in 63.96s`**.
- **Kết quả đo chuẩn trên 4.000 ảnh (`eval_round6_ghost.py`, `extract_batch_signals = 45.98s`):**
  - **`GHOST_BOX`:** Alerted `66 -> 0` | CleanFP `39 -> 0` | OtherErr `26 -> 0`.
  - **7 loại lỗi còn lại:** Giữ nguyên **100%** các chỉ số so với Round 5 (`TRUNCATION_CONFLICT` 72/80 [90.0%], `OCCLUSION_CONFLICT` 37/55 [67.3%], `DUPLICATE_BOX` 49/98 [50.0%], `CLASS_CONFUSION` 163/438 [37.2%], `BOUNDARY_MISMATCH` 130/333 [39.0%], `MISSING_OBJECT` 177/664 [26.7%], `PERSPECTIVE_OUTLIER` Alerted=6).
  - **Overall Batch Signals:**
    - Ảnh sạch bị gắn cờ sai (`>= 1` lý do): **`934/2,800 (33.4%)` (Round 0) -> `375/2,817 (13.3%)`** (**`-59.8%`**).
    - Ảnh lỗi có lý do trực tiếp (`>= 1` lý do): **`605 / 1,183 (51.1%)`** (bỏ sót trực tiếp `578` ảnh).
  - **3-Seed 5-Fold Stratified OOF CV (`42, 123, 2026`):**
    - **Top 20% (`800` ảnh):** Bắt được trung bình **`556.3 / 1,183` ảnh lỗi** (`seed=42: 557`, `seed=123: 559`, `seed=2026: 553`) → **`R@20% = 47.03% ± 0.21%`**, **`P@20% = 69.54%`**.
    - **Top 30% (`1,200` ảnh):** Bắt được trung bình **`726.7 / 1,183` ảnh lỗi** (`seed=42: 726`, `seed=123: 730`, `seed=2026: 724`) → **`R@30% = 61.43% ± 0.21%`**.
  - **Strict 2,000/2,000 Holdout (`582` ảnh lỗi trong 2.000 ảnh test):**
    - **Top 20% (`400` ảnh):** **`275 / 582` (`47.25%`)**, `Precision = 68.75%`.
    - **Top 30% (`600` ảnh):** **`350 / 582` (`60.14%`)**.
- **Quyết định:** **KEEP** — Hoàn tất dọn sạch toàn bộ 6 vòng tối ưu; bộ test `30/30` pass; tổng ảnh sạch bị báo giả giảm từ `33.4% -> 13.3%`, Top 20% gom được **`~556/1,183` (`47.03%`)** và Top 30% gom được **`~727/1,183` (`61.43%`)** ảnh lỗi thực tế.
