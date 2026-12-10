# 🎯 SpotlightQC — Reviewer Prioritization Assistant (Đề tài M13)

> **Hệ thống Phân luồng Ưu tiên, Kiểm duyệt theo Guideline Động & Khoanh vùng Rủi ro Nhãn 2D BBox tích hợp CVAT (BDD100K)**  
> *Multi-Signal Explainable Review Triage, Guideline-Driven QC & Defect Pinpointing Assistant*

---

## 1. Chạy nhanh cho Đồng đội (Clone về là chạy được ngay)

Repo trên nhánh `feat/bang-preflight-and-prelabel` đã đóng gói sẵn **Task mẫu 100 ảnh** (`exports/sample_task_100_20err/`: `80` ảnh sạch + `20` ảnh lỗi, kèm dự đoán `YOLO26m + SAHI 2x2` và model ranker `ranker_round6_3900.joblib` train độc lập trên 3.900 ảnh khác).

```bash
git clone -b feat/bang-preflight-and-prelabel https://github.com/gloryTran04/Build-Phase.git
cd Build-Phase
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

- **Chạy kiểm thử tự động (38 tests):**
  ```bash
  python -m pytest -q
  ```
- **Lưu ý tùy chọn `MobileSAM`:** `models/mobile_sam.pt` (38,8 MB) không đẩy lên Git theo `.gitignore`. Nếu chưa chép file weights vào `models/`, hệ thống **tự động fallback sang luật hình học 2D trên CPU** không lỗi. Khi có GPU + `models/mobile_sam.pt`, `MobileSAM` tự kích hoạt để soi sâu `OCCLUSION_CONFLICT` và `TRUNCATION_CONFLICT`.

---

## 2. Những gì Bản Tốt Nhất hiện tại ĐÃ LÀM ĐƯỢC

### A. Giao diện Kiểm duyệt & Trải nghiệm Reviewer (`app/streamlit_app.py`, `src/visualizer.py`)
1. **Task mẫu 100 ảnh nạp sẵn + 4.000 ảnh (20% lỗi) + 2.000 ảnh:** chuyển nhanh ngay ở Sidebar, kèm nút tải file ZIP chuẩn CVAT (`sample_task_100_cvat.zip`).
2. **Chống rối nhãn & Kính lúp So sánh 3 cột (`render_issue_zoom_comparison`):**
   - Ẩn bớt nhãn chữ trên các box không lỗi để hết che hình ở cảnh đêm/đông xe; tự động tăng sáng nhẹ ảnh ban đêm (`☀️ Tăng sáng ảnh đêm`).
   - Dưới ảnh toàn cảnh luôn có dải phóng to **3 ô song song**: **`1️⃣ Ảnh gốc phóng to`** | **`2️⃣ Người gán`** | **`3️⃣ AI so sánh`** (vẽ nét sắc sau khi zoom, thấy rõ từng lỗi lệch 4 cạnh, nhầm lớp, sót box, chạm mép đỏ, hay chồng lấn).
   - Có thêm chế độ **`⚖️ Song song Toàn ảnh (Người gán vs AI)`** và **`🧪 Kính lúp Đáp án Gốc (GT)`**.
3. **Động cơ Guideline Động (`src/guideline/`):**
   - Tải trực tiếp file **Guideline `.docx`** (`parse_guideline_docx`) hoặc chọn Preset (`V1 Thực chiến 24px`, `V1 Nghiêm ngặt .docx 0px`, `High-Recall Sweep`).
   - Tự do bật/tắt từng lỗi (`MISSING_OBJECT`, `CLASS_CONFUSION`, `BOUNDARY_MISMATCH`, `OCCLUSION_CONFLICT`, `TRUNCATION_CONFLICT`, `DUPLICATE_BOX`, `OUT_OF_SCOPE_CLASS`), chỉnh `min_box_px`, `% occluded` (kèm mốc `80%`), mép `truncated` (`left/right/bottom/top`), `IoU` cho phép, và **4 thanh trượt trọng số chấm điểm ưu tiên** (`Completeness`, `Taxonomy`, `Geometry`, `Attributes`) → bấm **`⚡ Áp dụng Guideline`** để xếp hạng lại hàng đợi ngay lập tức.
4. **Tích hợp CVAT Live (`src/cvat_bridge/`):** Deep-Link 1-click nhảy đúng Frame trên CVAT, kéo Job/Task trực tiếp bằng `cvat-sdk` và đẩy Issue khoanh sẵn tọa độ lên CVAT.

### B. Lõi Thuật toán 6+1 Vòng & Chấm điểm Động (`src/signals/`, `src/ranker/`)
- **Vòng 1C — `MobileSAM` 2-Stage Refiner (`src/signals/sam_refiner.py`):** Tầng 1 lọc ứng viên trên CPU, tầng 2 chạy `MobileSAM` trên đúng ~3–5% ảnh ứng viên (`~25s` cho 4.000 ảnh trên RTX 3050 Ti) để bắt `OCCLUSION_CONFLICT` và `TRUNCATION_CONFLICT` (kể cả cách mép `1–4px` và xe quay ngang), đồng thời xuất 4 đặc trưng liên tục `sam_*` cho Ranker.
- **Vòng 2 — `PERSPECTIVE_OUTLIER` (`src/signals/geometry_rules.py`):** Bỏ phạt diện tích xe gần camera, thay bằng tỷ lệ khung cực đoan + `joint_sky_z` + detector confirm veto (`-97,8%` báo giả ở lỗi này).
- **Vòng 3 — `BOUNDARY_MISMATCH` (`src/signals/model_disagreement.py`):** Thêm `compute_boundary_edge_metrics` (`sym4`) phân biệt che khuất 1 phía vs phình/co 4 cạnh thật; chấp nhận box lỏng nhẹ (`IoU >= 0,58`).
- **Vòng 4 — `MISSING_OBJECT`:** Kết hợp đồng thuận 2 thang `sqrt(full_conf * sahi_conf)`, ngưỡng diện tích theo nhóm class, cứu xe lớn tiền cảnh & VRU SAHI.
- **Vòng 5 — `CLASS_CONFUSION`:** Đồng thuận `full + SAHI`, same-class veto (`< 0,22`), phân tầng ngưỡng theo cặp nhầm.
- **Vòng 6 — `GHOST_BOX`:** Tắt cảnh báo `GHOST_BOX` mặc định (vốn chỉ đạt `1,5%` Precision), giữ đặc trưng liên tục cho Ranker.
- **Vòng 7 & Guideline Engine (`src/ranker/meta_ranker.py`):** 4-Model Ensemble (`0.42 LGBM + 0.28 HistGBDT + 0.20 ExtraTrees + 0.10 LogReg`) kết hợp **Guideline Compliance Score động (`predict_scores_with_guideline`)** theo trọng số người dùng chọn.

---

## 3. Bảng Chỉ số Đo thật (Zero-Leakage, Không Rò rỉ Thời gian Gán giả)

> Tất cả các mốc dưới đây đều tắt hoàn toàn thiên vị tốc độ gán giả (`neutral_no_rush_bias`) và không trùng ảnh/video với tập train `YOLO26m`.

### A. Trên Task mẫu 100 ảnh (`exports/sample_task_100_20err/`: `80` sạch + `20` lỗi = 20%)
- **Top 20% (`20` ảnh đầu):** **`60,0%` (`12/20`)** | **Top 30% (`30` ảnh):** **`70,0%` (`14/20`)** | **CleanFP:** **`10,0%` (`8/80`)**.

### B. Trên Tập Chuẩn Mới 4.000 ảnh Độc lập (`exports/isolated_6class_4k_20err/`: `3.200` sạch + `800` lỗi = 20%)

| Kịch bản Guideline | Direct Recall (`800` lỗi) | CleanFP (`3.200` sạch) | CV `R@20%` (`800` ảnh) | CV `R@30%` (`1.200` ảnh) | Holdout 2k/2k (`R@20%` / `R@30%`) |
|---|---:|---:|---:|---:|---:|
| **Config Round 7 (High-Recall mặc định)** | **`69,62%`** *(`557/800`)* | `31,13%` *(`996`)* | `53,75%` | `66,38%` | **`56,72%`** / **`69,15%`** |
| **Guideline V1 Strict (`.docx`: `0px`, 4 mép)** | `68,88%` *(`551/800`)* | `27,75%` *(`888`)* | **`54,33%`** | **`66,62%`** | `55,97%` / `67,16%` |
| **Guideline V1 Balanced (`24px`, 3 mép)** | `52,25%` *(`418/800`)* | `16,03%` *(`513`)* | `52,88%` | `65,04%` | `51,99%` / `65,67%` |
| **Guideline Custom (`32px` + ưu tiên Attr/Miss)** | `49,12%` *(`393/800`)* | **`14,59%`** *(`467`)* | `52,54%` | `65,21%` | `51,00%` / `63,93%` |

- Riêng ở **V1 Strict (`.docx`)**: `OCCLUSION_CONFLICT` đạt **`71,4%` Recall** (`CleanFP = 0,7%`), `TRUNCATION_CONFLICT` đạt **`71,6%` Recall** (`CleanFP = 1,0%`).
- Trên tập **4.000 ảnh 30% lỗi** trước đây (`exports/isolated_6class_4k_30err/`): **Round 6** giảm CleanFP từ `33,4% → 13,3%`, đạt `CV R@20% = 47,03%` (`P@20% = 69,54%`, trần toán học 67,6%), `CV R@30% = 61,43%`.

---

## 4. Phần CẦN CẢI THIỆN TIẾP (Dành cho Nhóm & AI Agents)

1. **Chốt thí nghiệm thực tế `Review Time Saved` trên CVAT (Bắt buộc cho báo cáo M13):**
   - Đã có sẵn gói `sample_task_100_cvat.zip`: cần bấm giờ thật 1 người duyệt tuần tự 100 ảnh trên CVAT (Baseline) vs 1 người dùng SpotlightQC duyệt Top 20–30% (Pilot) để lấy số phút thực tế thay cho số ước tính công thức.
2. **Trần kỹ thuật của 1 model `YOLO26m` ở nhóm vật nhỏ `< 24px` (`MISSING_OBJECT`):**
   - Hiện tại ~50% các ca lỗi bị sót là vật thể `< 24×24px` ở xa mà 1 model không tự tin (`conf < 0,55`). Nếu hạ ngưỡng nữa thì `CleanFP` tăng mạnh (`29% → 55%`). Hướng khắc phục lâu dài: train detector ở độ phân giải cao hơn (1280px+) hoặc áp dụng chuẩn guideline kích thước theo bài toán.
3. **Lệch định nghĩa lớp `car / van / truck`:**
   - Trọng số `YOLO26m` hiện gộp xe van/bán tải vào `car`, trong khi BDD100K gốc gán nhiều xe van là `truck` → tự sinh báo giả `CLASS_CONFUSION` (`truck -> car`). Cần đồng bộ lại nhãn tập train nếu muốn đẩy `CLASS_CONFUSION` Precision lên `70%+`.
4. **Hàng đợi xử lý nền (Background Job Queue) khi chạy Server nhiều người dùng:**
   - Nếu đưa lên 1 GPU Server cho nhiều Reviewer upload batch lớn (`2.000–4.000` ảnh) cùng lúc, cần tách khâu chạy `YOLO + MobileSAM` vào worker queue tuần tự để tránh đụng VRAM.

---

## 5. AI-to-AI Handoff Protocol (Bối cảnh Kỹ thuật cho AI Agent tiếp nhận sau)

Nếu bạn là một AI Agent được giao tiếp tục phát triển repo này, hãy tuân thủ đúng các quy ước sau:

### Cấu trúc thư mục chính
- `src/guideline/`: `profile.py` (`GuidelineProfile`, `apply_guideline_to_config`, `builtin_guideline_presets`) & `docx_parser.py` (`parse_guideline_docx` — chỉ parse 2D BBox, bỏ qua Polygon/Polyline).
- `src/signals/`:
  - `extractor.py`: `extract_batch_signals(frames, config, guideline=None)` — điều phối 4 luồng + CCCL + MobileSAM + xuất `feature_df` (104 cột gồm `sam_*` & `guideline_weighted_risk`).
  - `sam_refiner.py`: `refine_batch_geometry_with_sam(...)` — tầng 1 CPU + tầng 2 `MobileSAM`.
  - `model_disagreement.py`, `cccl_confident_learning.py`, `geometry_rules.py`, `scene_and_telemetry.py`.
- `src/ranker/meta_ranker.py`: `SpotlightQCMetaRanker` (`fit_predict_oof`, `predict_scores`, `predict_scores_with_guideline`) & `compute_guideline_compliance_score`.
- `app/streamlit_app.py`: Web UI chính (5 tab + Kính lúp 3 cột + Panel cấu hình Guideline).
- `tests/`: `test_guideline.py`, `test_visualizer.py`, `test_signals.py`, `test_cccl_algorithm.py`, `test_ranker_cvat_and_e2e.py`, `test_streamlit_ui.py`, `test_cvat_live_sync.py`, `test_local_detector.py`, `test_data_and_simulator.py`.

### 5 Quy tắc Bất di bất dịch (Do NOT Violate)
1. **KHÔNG sửa dữ liệu benchmark gốc** (`exports/isolated_6class_4k_30err/`, `exports/isolated_6class_4k_20err/`, `exports/sample_task_100_20err/`). Khi thử nghiệm mới, luôn tạo tập mới hoặc chạy đọc-only.
2. **KHÔNG dùng `RUSHED_ANNOTATION` / rush bias giả** trong benchmark (`telemetry_mode: neutral_no_rush_bias`).
3. **KHÔNG đánh giá Ranker bằng tập đã dùng để train `YOLO26m`** (`exports/reviewed_2k_split_manifest.json` là tập đã train — chỉ dùng tập `isolated_*` để đánh giá không rò rỉ).
4. **Giữ thuật toán tổng quát (`dataset-agnostic`)**: không hardcode quy tắc chỉ đúng riêng cho BDD100K; mọi tham số điều chỉnh phải đi qua `GuidelineProfile` / `configs/config.yaml`.
5. **Luôn chạy `python -m pytest -q` sau mọi chỉnh sửa** (mốc hiện tại: **`38 passed`**) và cập nhật `OPTIMIZATION_LOG.md` nếu đổi ngưỡng thuật toán.
