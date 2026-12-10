# MASTER PROJECT HANDOFF & COMPLETE CONTEXT — M13 (`SpotlightQC v2.0`)

> [!IMPORTANT]
> **Hướng dẫn dành cho AI tiếp nhận tài liệu này:**
> Đây là bản hồ sơ kỹ thuật toàn diện (Single Source of Truth) của dự án **Đề tài M13 — Reviewer Prioritization Assistant (`SpotlightQC v2.0`)**. Sau khi đọc tài liệu này, bạn nắm đầy đủ 100% bối cảnh đề tài, dữ liệu, kiến trúc toán học/thuật toán, mã nguồn Backend/Frontend, kết quả thực nghiệm đã đạt được và các điểm còn hạn chế cần hoàn thiện tiếp.

---

## 1. Ngữ Cảnh Người Dùng, Nhóm Đồ Án & Quy Tắc Làm Việc Bắt Buộc

- **Chủ sở hữu & Người phát triển chính phần M13 Core:** **Vinh** (`gloryTran04`, email Drive/GitHub: `tqvinh20804@gmail.com`).
- **Cấu hình máy Local của Vinh:** MacBook `Intel Core i5-8259U`, **`8 GB RAM`**, macOS (không có GPU NVIDIA rời; mọi tác vụ train model nặng chạy trên Google Colab T4 GPU, còn toàn bộ hệ thống chấm điểm 12 bộ bắt lỗi, Meta-Ranker, Active Learning và Web App chạy mượt trên CPU MacBook `< 150 MB RAM`).
- **Đường dẫn Workspace Local:** `/Users/macintoshhd/Documents/Build_phase`
- **Trạng thái Git hiện tại:**
  - Repo GitHub nhóm: `https://github.com/gloryTran04/Build-Phase`
  - Nhánh hiện tại: **`feat/vinh-meta-ranker`** (tách từ `main` tại commit `ff6cf41`; nhánh `main` giữ nguyên sạch sẽ).
  - **QUY TẮC SỐ 1 (BẮT BUỘC):** **TUYỆT ĐỐI KHÔNG tự ý chạy `git commit` hay `git push` (và không hỏi lặp lại việc commit)** cho đến khi Vinh trực tiếp ra lệnh.
  - **QUY TẮC SỐ 2 (GIAO DIỆN UI):** Mọi giao diện Web phải chuẩn công nghiệp thực tế (**`0% mùi AI`** — tuyệt đối không dùng emoji trên UI, không dùng gradient tím/hồng/neon hay glassmorphism; chỉ dùng hệ màu trung tính **`Shadcn UI Zinc` Light/Dark** + icon nét mảnh đơn sắc **`Lucide`** + bố cục kiểu **`satnaing/shadcn-admin` kết hợp `Voxel51 FiftyOne`**).
  - **Ngôn ngữ giao tiếp với Vinh:** Tiếng Việt ngắn gọn, rõ ràng, đi thẳng vào trọng tâm kỹ thuật.
- **Nhóm thực hiện (5 thành viên):** `Bằng`, `Vinh`, `Châu`, `Thái`, `Giang`.
  - **Phần của Bằng & cả nhóm đã làm trước đó:** Preflight dữ liệu, chia gói `2.000` ảnh giao thông BDD100K rút gọn **6 class cốt lõi** (`car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus`) chia đều cho 5 thành viên gán/kiểm nhãn trên **CVAT**, đóng gói thành `bdd100k_6class_yolo26m_complete.zip` (`1,500 Train + 200 Val + 300 Test = 2,000 ảnh 1280×720`) và train một model đơn cơ sở `YOLO26m` (`bang_single_yolo26m_predictions.parquet`, `50,885` boxes).
  - **Phần của Vinh (Trọng tâm Đề tài M13 — `SpotlightQC v2.0`):** Xây dựng toàn bộ hệ thống **Trợ lý Ưu tiên Kiểm duyệt & Khoanh vùng Lỗi Nhãn Đa Tín hiệu** từ bước nâng cấp dàn model đa kiến trúc có Domain Adaptation trên Colab (`YOLO26m-DA + RT-DETR-l` + `SAHI` + Temperature Scaling) $\rightarrow$ 12 Bộ Bắt Lỗi chuyên sâu (`CCCL Confident Learning`, Hình học, Bối cảnh, Telemetry, Pre-label Diff) $\rightarrow$ Meta-Ranker + Domain Adaptation + Online Active Learning $\rightarrow$ Ngân sách kiểm duyệt linh hoạt `Top K%` / `Smart Auto-Stop` $\rightarrow$ Cầu nối 2 chiều `CVAT` $\rightarrow$ Ứng dụng **Production Web App (`FastAPI` + `React 18 / TypeScript / Shadcn UI` + Trình sửa Bounding Box trực tiếp trên ảnh `1280×720`)**.

---

## 2. Đề Tài Là Gì? Bài Toán Thực Tế Cần Giải Quyết (`M13`)

- **Tên đề tài:** **M13 — Reviewer Prioritization Assistant (`SpotlightQC v2.0`: Multi-Signal Explainable Review Triage, Defect Pinpointing & Direct Annotation Cleaning Workbench for BDD100K)**.
- **Nỗi đau thực tế trong công nghiệp gán nhãn (Data-Centric AI / ADAS):**
  1. Trong các dự án xe tự hành (`BDD100K`, ảnh `1280×720` dày đặc 15–40 vật thể/ảnh), quy trình QA truyền thống duyệt tuần tự từ ảnh `#1` đến `#2000` hoặc lấy mẫu ngẫu nhiên `20%` (`Random Spot-Check`) làm **lãng phí 70%–85% giờ công của Senior Reviewer** vào những ảnh đã gán đúng hoàn toàn.
  2. Ngược lại, do mỏi mắt (reviewer fatigue), con người lại bỏ lọt các lỗi chí mạng cho an toàn giao thông (`pedestrian`, `traffic light`, `traffic sign` nhỏ ở xa, xe bị che khuất ban đêm/trời mưa/lóa đèn pha, gán nhầm `car ↔ truck`, `traffic sign ↔ traffic light`, quên tích `occluded`/`truncated`, hoặc lỡ tay bấm `Delete` xóa nhầm box Pre-label đúng).
  3. Nếu chỉ lấy 1 model YOLO đơn lẻ đem so khớp thô (`Naive Single-Model Disagreement`) thì thất bại nặng ở cảnh ban đêm/mưa: nơi model kém tự tin nhất hoặc bắt nhầm bóng phản chiếu trên mặt đường ướt thành xe (`false alarms`), làm Reviewer mất niềm tin vào công cụ.
- **Mục tiêu cốt lõi của M13 (`SpotlightQC v2.0`):**
  1. **Xếp hạng ưu tiên thông minh (Review Triage Ranking):** Chấm điểm rủi ro lỗi `Risk Score` (`0..100`) cho từng ảnh trong lô dữ liệu, đẩy các ảnh có xác suất chứa lỗi nhãn cao nhất (đặc biệt là lỗi nhóm đối tượng an toàn `VRU / Safety-Critical`) lên đầu hàng đợi.
  2. **Ngân sách kiểm duyệt linh hoạt theo thực tế vận hành (`Flexible Top K%` & `Smart Auto-Stop`):** Không ép cứng mức `20%` — cho phép QC Lead tự kéo chọn bất kỳ lát cắt ngân sách nào (`Top 5%`, `10%`, `20%`, `30%`, `100%`), lọc theo ngưỡng `Risk >= X`, hoặc bấm **`Smart Auto-Stop`** (hệ thống tự tìm điểm gãy thống kê khi cửa sổ trượt 25 ảnh liên tiếp có tỷ lệ lỗi kỳ vọng rơi xuống dưới ngưỡng an toàn `4%`).
  3. **Khoanh vùng đúng hộp lỗi & Giải thích nguyên nhân tường minh (Explainable Pinpointing):** Không chỉ báo chung chung *"ảnh này nghi lỗi"*, mà chỉ đích danh **`Box #ID` nào sai (hoặc tọa độ `[x1, y1, x2, y2]` nào bị bỏ sót)**, thuộc **mã lỗi nào trong 12 Bộ Bắt Lỗi**, kèm câu giải thích tiếng Việt cụ thể.
  4. **Trực quan hóa & Sửa nhãn trực tiếp ngay trên Web + Chấm lại điểm tức thì (`In-App Direct Box Editing & <70ms Live Re-Scoring`):** Reviewer nhìn ảnh gốc `1280×720`, kéo 8 chốt góc/cạnh của bounding box, vẽ thêm box thiếu, xóa box ma/trùng, hoặc bấm **`1-Click Smart Fix`** để sửa ngay tại chỗ $\rightarrow$ điểm `Risk Score` giảm tức thì về vùng sạch, đồng thời kích hoạt **Online Active Learning** cập nhật lại thứ tự ưu tiên của cả lô `2.000` ảnh trong `< 50 ms` và xuất ra bộ dữ liệu sạch chuẩn **`BDD100K JSON` / `CVAT 1.1 XML` / `YOLO 6-Class ZIP`**.

---

## 3. Toàn Bộ Những Gì Dự Án Đã Xây Dựng Được (Kiến Trúc 5 Tầng)

```mermaid
flowchart TD
  D["Dữ liệu thật BDD100K (2.000 ảnh HD 1280x720 + Nhãn 5 thành viên CVAT / Val Benchmark)"] --> M["Tầng 1: Dàn Detector Đa Kiến Trúc trên Colab T4 (YOLO26m-DA CNN + RT-DETR-l Transformer + 2x2 SAHI + Temp Scaling T_d)"]
  M --> S["Tầng 2: 12 Bộ Bắt Lỗi Chuyên Sâu (CCCL Cleanlab t_{c,d} + Hình học 0-AI + Quang học Bối cảnh + Telemetry + Pre-Label Diff -> 45 Features)"]
  S --> R["Tầng 3: Hybrid Meta-Ranker + Unsupervised Domain Adaptation (HistGBDT d3/d4 + SignedLogLogReg + DomainRelativeRiskCalibrator + w_DA)"]
  R --> A["Tầng 4: Online Active Learning (<50ms Beta-Binomial Pattern Posterior + Martingale Ridge Residual) & Smart Auto-Stop"]
  A --> W["Tầng 5: Production Web App (FastAPI + React 18 / TypeScript / Shadcn Zinc + FiftyOne 8-Handle Box Editor + 2-Way CVAT Bridge)"]
```

### Tầng 1 — Huấn Luyện Cặp Song Kiếm Đa Kiến Trúc + Photometric Domain Adaptation trên Google Colab GPU T4
- **File Notebook:** `notebooks_cloud/M13_Colab_2K_DA_Ensemble_AutoResume.ipynb` (thiết kế **Auto-Resume bất tử**: lưu checkpoint thẳng vào Google Drive `SpotlightQC_M13` sau mỗi epoch và mỗi shard 50 ảnh inference; đứt mạng hay hết quota GPU chuyển tài khoản khác vẫn chạy nối tiếp chính xác từ epoch/shard đang dở).
- **Photometric Domain Adaptation:** Tự động phân tích 4 tiểu miền ánh sáng/thời tiết và tổng hợp thêm **`349` ảnh giả lập Đêm + Lóa đèn pha + Sương mưa** từ ảnh ban ngày (giữ nguyên tọa độ nhãn chuẩn), nâng tập train từ `1.500` lên **`1.849` ảnh**.
- **Nhánh 1 (`CNN` cục bộ sắc nét): `YOLO26m-DA`** (`40 epochs, imgsz=768, AdamW`) $\rightarrow$ đạt **`66.8% mAP50`**, **`37.9% mAP50-95`** (`car: 75.5% mAP50`, `pedestrian: 70.4% mAP50`, `traffic light: 66.9% mAP50`, `bus: 66.4% mAP50`).
- **Nhánh 2 (`Vision Transformer` toàn cục): `RT-DETR-l`** (`25 epochs, imgsz=768`) $\rightarrow$ dùng cơ chế Global Self-Attention để khử bóng phản chiếu trên mặt đường ướt/kính xe, đạt **`69.0% mAP50`**, **`39.1% mAP50-95`**, **`Recall = 64.5%`** (`car: 78.3% mAP50`, `pedestrian: 71.8% mAP50`, `traffic light: 70.0% mAP50`, `bus: 69.4% mAP50`).
- **Per-Domain Temperature Scaling ($T_d$):** Tối ưu nhiệt độ hiệu chuẩn xác suất riêng cho 4 tiểu miền trên tập Val (`daytime_clear: 0.6267`, `dawn_dusk: 0.6328`, `night_clear: 0.6629`, `adverse_weather: 0.6328`), kéo sai số hiệu chuẩn **`ECE` xuống chỉ còn `1.72%` (Ban ngày) và `4.88%` (Ban đêm)**.
- **5-View Consensus + `2×2 SAHI` Sliced Inference:** Chạy tổ hợp đa góc nhìn (Full-frame + Horizontal Flip TTA trên cả `YOLO26m-DA` và `RT-DETR-l` + cắt lưới `2×2 SAHI` quét vật thể nhỏ ở xa), gom cụm Weighted Boxes Fusion lưu số phiếu đồng thuận `__votes__`, `__vote_ratio__`, `__dual_scale__` và vector xác suất đủ 10 lớp vào **`data/vinh_da_ensemble_predictions.parquet` (`92,825` boxes trên `2,000` ảnh)**.

### Tầng 2 — 4 Luồng Tín Hiệu + CCCL + Pre-Label Diff = 12 Bộ Bắt Lỗi Cụ Thể (`45` Cột Đặc Trưng)
Được cài đặt trong `src/signals/` (`extractor.py`, `cccl_confident_learning.py`, `model_disagreement.py`, `geometry_rules.py`, `scene_and_telemetry.py`, `prelabel_diff.py`):

| STT | Mã Bộ Bắt Lỗi (`issue_type`) | Module Nguồn | Cơ Chế Phát Hiện Toán Học | Thao Tác `1-Click Smart Fix` Trên Web |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `CLASS_CONFUSION` | `cccl_confident_learning.py` | Thuật toán Cleanlab/ObjectLab off-diagonal: box người gán lớp $y$ nhưng đồng thuận đa mô hình vượt ngưỡng tự tin theo miền $t_{c^*, d}$ cho lớp $c^* \neq y$. | Đổi nhãn `category` sang lớp đồng thuận. |
| 2 | `MISSING_OBJECT` | `cccl_confident_learning.py` + `model_disagreement.py` | Hộp đồng thuận đa góc nhìn / `2×2 SAHI` có xác suất vượt ngưỡng miền $t_{c,d}$ nhưng không khớp bất kỳ box nào của người (`IoU < 0.35`), nhân trọng số an toàn ADAS (`pedestrian: 2.2x`). | Chèn trực tiếp box bị bỏ sót (`bbox_hint`) vào ảnh. |
| 3 | `GHOST_BOX` | `cccl_confident_learning.py` | Box người vẽ có diện tích $\ge 220\text{ px}^2$, không bị che khuất/cắt mép nhưng `0/5` góc nhìn AI thấy vật thể thật (bắt bóng phản chiếu/vẽ nhầm nền). | Xóa hộp ma khỏi danh sách nhãn. |
| 4 | `BOUNDARY_MISMATCH` | `cccl_confident_learning.py` + `model_disagreement.py` | Khớp cùng class nhưng `IoU` thấp hơn chuẩn từng lớp (`0.48..0.62`) hoặc độ lệch bao hàm `ContainmentGap` lớn (vẽ quá hẹp cắt cụt thân xe hoặc quá rộng lẫn nền). | Snap khít khung đồng thuận hoặc kéo 8 chốt viền. |
| 5 | `DUPLICATE_BOX` | `geometry_rules.py` | Hai box cùng nhóm phương tiện/người đè khít lên nhau (`IoU >= 0.72` hoặc tỷ lệ lọt lòng `IoA >= 0.90` kèm tương đồng kích thước `IoU >= 0.62`). | Xóa box vẽ đúp trùng lặp. |
| 6 | `OCCLUSION_CONFLICT` | `geometry_rules.py` | Hai vật thể giao cắt độ sâu (box bị đè $\ge 32\%$ diện tích bởi vật thể tiền cảnh có đáy $y_2$ thấp hơn) nhưng cờ `occluded = False`. | Bật cờ `occluded = True`. |
| 7 | `TRUNCATION_CONFLICT` | `geometry_rules.py` | Cạnh box chạm sát biên ảnh `1280×720` (`<= 4px`) nhưng quên bật cờ `truncated = False`. | Bật cờ `truncated = True`. |
| 8 | `TINY_OR_INVALID_BOX` | `geometry_rules.py` | Box suy biến kích thước `< 4px` hoặc tọa độ âm/vượt khung do click trượt chuột trong CVAT. | Dọn bỏ box suy biến `< 4px`. |
| 9 | `PERSPECTIVE_OUTLIER` | `geometry_rules.py` | Tự hiệu chuẩn thống kê Robust Z-Score (Median/MAD) trên chính lô dữ liệu để bắt box có tỉ lệ rộng/cao (`aspect ratio`) hoặc chiều cao theo trục tung $y$ lệch chuẩn phối cảnh camera hành trình (`|z| > 3.5`). | Căn chỉnh lại viền khung bất thường tỉ lệ. |
| 10 | `RUSHED_ANNOTATION` | `scene_and_telemetry.py` | Tốc độ gán mỗi box của Annotator nhanh bất thường so với trung vị lô (`tel_speed_ratio < 0.50`). *(Tự động vô hiệu hóa an toàn nếu dữ liệu xuất từ CVAT XML không có đồng hồ bấm giờ).* | Rà soát toàn cảnh và ký duyệt `Mark Frame Verified`. |
| 11 | `ACCIDENTAL_DELETION` | `prelabel_diff.py` | So khớp bản nháp `Pre-label` với bản Annotator nộp: bắt chính xác trường hợp Annotator lỡ tay bấm `Delete` xóa mất box Pre-label có độ tự tin cao (`conf >= 0.80`). | Khôi phục (`Restore`) tức thì box bị xóa nhầm. |
| 12 | `RUBBER_STAMP_SUBMISSION` | `prelabel_diff.py` | Cảnh phức tạp ($\ge 8$ vật thể) nhưng Annotator giữ nguyên $\ge 95\%$ tọa độ nháp không chỉnh một pixel nào và bấm nộp siêu tốc ("đóng dấu cao su"). | Kiểm định lại khung hình và xác nhận duyệt. |

*(Ngoài ra `prelabel_diff.py` còn bắt cả `SUSPECT_RECLASSIFY` khi Annotator sửa nhãn đúng của Pre-label sang class lạ, được gộp chuẩn hóa cùng nhóm `CLASS_CONFUSION` trên bộ lọc 12 Detectors).*

### Tầng 3 — Chuyên Đề Domain Adaptation (`src/signals/domain_adaptation.py`)
Giải quyết triệt để hiện tượng **Domain Shift** khi áp dụng hệ thống giữa 4 tiểu miền vận hành (`daytime_clear`, `dawn_dusk`, `night_clear`, `adverse_weather` mưa/sương/tuyết):
1. **Empirical-Bayes Domain-Stratified Cleanlab Thresholds ($t_{c,d}$):** Ước lượng ngưỡng tự tin riêng cho từng cặp `(lớp vật thể c, tiểu miền d)` có co cụm phân cấp (hierarchical shrinkage $\tau=12$) về ngưỡng toàn cục $t_c$ để các cặp hiếm (ví dụ `bus` trong đêm mưa) không bị nhiễu.
2. **Test-Time Within-Domain Robust Z-Normalization (`DomainRelativeRiskCalibrator`):** Chuẩn hóa tín hiệu bất đồng thô theo `Median` và `MAD` nội bộ của từng tiểu miền ngay lúc suy luận (test-time alignment), giúp ảnh Đêm/Mưa đứng ngang hàng công bằng với ảnh Ban ngày mà không cần nhãn lỗi của miền đích.
3. **Covariate-Shift Importance Weighting ($w_{\text{DA}}(x)$):** Dùng bộ phân biệt miền Logistic Regression ước lượng tỷ số mật độ $w_{\text{DA}}(x) = \frac{P(\text{target}|x_{\text{scene}})}{P(\text{source}|x_{\text{scene}})}$ khi huấn luyện Meta-Ranker từ miền nguồn sang miền đích không nhãn.

### Tầng 4 — Dual-Mode Meta-Ranker & Online Active Learning (`< 50 ms`)
- **Dual-Mode Hybrid Meta-Ranker (`src/ranker/meta_ranker.py`):**
  - Tổ hợp Soft-Voting gồm 3 nhánh bổ trợ nhau: `HistGradientBoostingClassifier(max_depth=3)` + `HistGradientBoostingClassifier(max_depth=4)` + `_SignedLogLogisticClassifier` (trên không gian đặc trưng `sign(x)*log1p(|x|)` chống ngoại lai), đi qua `_QCInteractionFeatureAugmenter` và `DomainRelativeRiskCalibrator`, kết hợp `5%` prior giải tích `score_analytical_prior`.
  - **Cơ chế Dual-Mode tự động:** Huấn luyện song song `model` (`45` đặc trưng có telemetry) và `vision_model` (`43` đặc trưng thuần thị giác); khi nạp file `CVAT XML` thực tế không có thời gian bấm giờ, hệ thống tự nhận diện phương sai `tel_speed_ratio == 0` và chuyển sang `vision_model` để không bị nhiễu.
  - Tính luôn **Độ bất định nhận thức (`Epistemic Uncertainty`)** từ độ lệch chuẩn dự đoán giữa 3 thành viên ensemble kết hợp Shannon Entropy.
- **Online Active Learning (`ActiveLabelCleaningEngine` trong `src/ranker/active_learning.py`):**
  - Mỗi khi Reviewer sửa xong 1 ảnh hoặc bấm `Confirm Defect` / `Mark Clean Pass` / `Mute Pattern` trên giao diện Web, hệ thống chạy **3 bước cập nhật tức thời trong `~43–50 ms`** cho toàn bộ `2.000` ảnh mà không cần retrain nặng:
    1. *Surprise-Calibrated Beta-Binomial Pattern Posteriors:* Cập nhật hệ số tin cậy hậu nghiệm cho từng mẫu lỗi cụ thể (`pattern_key`, ví dụ `MISSING_OBJECT:pedestrian:night` vs `OCCLUSION_CONFLICT:car`).
    2. *Zero-Centered Martingale Residual Ridge:* Học phần dư log-odds có điều chuẩn L2 (`Ridge(alpha=45.0)`) trên không gian đặc trưng thị giác chuẩn hóa IQR (chỉ kích hoạt mượt từ $\ge 4$ lượt phản hồi để chống overfit).
    3. *Boundary-Gated Acquisition:* Cộng thưởng khám phá `4 * p * (1 - p) * uncertainty` tập trung đúng vùng biên cắt ngân sách `Top K%`.

### Tầng 5 — Ứng Dụng Web Thực Tế (`FastAPI` + `React 18 / TypeScript / Shadcn Zinc` + `FiftyOne Box Editor`)
Thay thế hoàn toàn giới hạn của bản demo Streamlit cũ (bản `app/streamlit_app.py` vẫn được giữ lại và pass test để tương thích ngược) bằng kiến trúc Web 2 tầng chuyên nghiệp:
- **Backend (`src/api/server.py`, `src/api/state.py`, `src/api/schemas.py`):**
  - Quản lý đồng thời nhiều bộ dữ liệu thật trong bộ nhớ với cache tín hiệu trên ổ đĩa (`outputs/webapp_signal_cache_*.joblib`, khởi động `< 1.5s`, tốn `< 140 MB RAM`).
  - **Nạp sẵn 2 bộ dữ liệu thật `2.000` ảnh Full HD `1280×720` chuyển đổi 1-Click ngay trên thanh Header:**
    1. `vinh_team_6class_2k` *(Mặc định)*: **`2.000` ảnh gốc 6-class gán thật trên CVAT bởi cả 5 thành viên (`bang`, `chau`, `giang`, `thai`, `vinh`)** + **`92.825` hộp dự đoán `YOLO26m-DA + RT-DETR-l`**. Hỗ trợ lọc theo đúng tên từng thành viên trong nhóm!
    2. `eval_2k_benchmark`: **`2.000` ảnh BDD100K Val** kèm `ground_truth_errors.json` để đo trực tiếp `Ground-Truth Recall@K`, `Safety Recall@K`, `Precision@K`, `Lift@K`.
  - **Chấm lại điểm đơn khung hình thật `< 70 ms` (`rescore_single_frame`):** Khi người dùng sửa/vẽ/xóa bounding box trên Web, Backend chạy lại thật toàn bộ `extract_single_frame_signals` + `evaluate_prelabel_human_diff` + `SpotlightQCMetaRanker` + `ActiveLabelCleaningEngine.rerank_queue_online` và lưu bản sửa không phá hủy gốc vào `outputs/webapp_edits_{dataset_id}.json` (có nút `Reset` về nhãn gốc bất kỳ lúc nào).
  - Hỗ trợ upload nóng file thật **`.xml` (`CVAT 1.1`)**, **`.json` (`BDD100K`)**, **`.zip` (`ảnh + nhãn YOLO .txt`)**, đồng bộ 2 chiều với **`app.cvat.ai`** (`connect`, `pull-job`, `push-issues`), và xuất dữ liệu đã làm sạch ra **4 định dạng** (`bdd100k_json`, `cvat_xml`, `yolo_zip`, `triage_csv`).
- **Frontend (`web/` — `React 18`, `TypeScript`, `Vite`, `Tailwind CSS`, `@tanstack/react-table`, `lucide-react`):**
  - Build ra gói tĩnh siêu nhẹ (`80.5 kB` gzipped) được chính `FastAPI` phục vụ chung trên **1 cổng duy nhất `http://127.0.0.1:8000`** qua lệnh `bash scripts/run_webapp.sh`.
  - Giao diện **`Shadcn Zinc` (`Dark` / `Light` toggle)** chuẩn công nghiệp (`0%` emoji, `0%` neon/gradient), gồm **5 màn hình**:
    1. **`Triage & Box Editor` (`TriageWorkstationPage.tsx` + `BoundingBoxStage.tsx` + `DefectActionPanel.tsx`):** Bố cục 3 cột gồm Hàng đợi ưu tiên (`J/K` điều hướng nhanh) + Khung vẽ tương tác `1280×720` kiểu `FiftyOne` (**kéo di chuyển box, nắm 8 chốt góc/cạnh resize, phím `N` vẽ box mới, phím `M` bật lớp đối chiếu 5-View Ensemble Predictions, lăn chuột Zoom `1x–5.5x`, `Space + Drag` Pan, `Del` xóa box, `Ctrl+Z` hoàn tác nhiều bước**) + Cột Thẻ lỗi chi tiết có nút **`1-Click Smart Fix`** cho từng lỗi hoặc **`Apply All Smart Fixes`**, kèm nút phản hồi Active Learning.
    2. **`Queue Data Table` (`QueueDataTablePage.tsx`):** Bảng dữ liệu `@tanstack/react-table` 2.000 dòng kèm thanh lọc đa chiều Dashed-Border Faceted Filter cho **12 Bộ Bắt Lỗi**, 4 tiểu miền, mức ưu tiên, thành viên gán nhãn, trạng thái `Edited Only`.
    3. **`12-Detector & ROI` (`DetectorAnalyticsPage.tsx`):** Biểu đồ đường cong `Multi-Budget Defect Capture Gain Curve`, vạch `Smart Auto-Stop`, bảng thống kê 4 tiểu miền ánh sáng/thời tiết, bảng ROI đa ngân sách (`Top 5%..100%`) và ma trận độ phủ toàn bộ **12 Bộ Bắt Lỗi** (click vào dòng nào tự lọc hàng đợi theo đúng bộ bắt lỗi hoặc mức ngân sách đó).
    4. **`Pre-Label Diff` (`PrelabelDiffPage.tsx`):** Màn hình chuyên soi đối chiếu bản nháp Pre-label với bản nộp để khôi phục nhanh các ca xóa nhầm (`ACCIDENTAL_DELETION`) hoặc nộp ẩu (`RUBBER_STAMP_SUBMISSION`).
    5. **`CVAT Sync & Upload` (`CvatSyncUploadPage.tsx`):** Kéo-thả file `.xml / .json / .zip` mới từ máy hoặc nhập Token kết nối thẳng tới `app.cvat.ai` để kéo Job về kiểm định và đẩy ghim lỗi `Issue Pins` ngược lên CVAT.

---

## 4. Các Con Số Thực Nghiệm & Nghiệm Thu Đã Đạt Được

Toàn bộ dự án đã vượt qua kịch bản tổng nghiệm thu tự động (`scripts/evaluate_m13_project_readiness.py` $\rightarrow$ `outputs/M13_FINAL_EVALUATION_SCORECARD.md`) với kết quả **`9/9 Hạng mục PASS`** và **`41/41` bài kiểm thử `pytest` PASS (`0` lỗi)**:

1. **Đối chứng chính thức trên `2.000` ảnh BDD100K Val thực tế (cùng ngân sách duyệt `Top 20% = 400 ảnh`):**
   - `Baseline 1 — Random Spot-Check 20%`: `Error Recall = 18.81%` | `Safety Recall = 22.97%` | `Precision = 18.25%`
   - `Baseline 2 — Box-Count Heuristic`: `Error Recall = 21.65%` | `Safety Recall = 25.68%` | `Precision = 21.00%`
   - `Baseline 3 — Naive Single-Model YOLO`: `Error Recall = 23.71%` | `Safety Recall = 25.68%` | `Precision = 23.00%`
   - **`SpotlightQC v2.0 (4-Signal + CCCL + DA + Online Active Learning)`**:
     - **`Error Recall @ Top 20% = 71.13%`** (**gấp `3.78 lần`** Random, **gấp `3.00 lần`** so khớp YOLO đơn thuần!)
     - **`Safety-Critical Recall @ Top 20% = 75.68%`** (ưu tiên bắt trúng hơn 3/4 số lỗi liên quan người đi bộ/đèn/biển báo chỉ trong 20% ảnh đầu)
     - **`Precision @ Top 20% = 69.00%`** (ở `Top 5%` đạt `100.0%` Precision, ở `Top 10%` đạt `93.50%` Precision & bắt gọn `48.20%` tổng lỗi!)
     - **`Review Time Saved = 88.13%`** (`158.2 phút` so với `1.324 phút` duyệt tay 100% nhờ kết hợp cắt lát hàng đợi + khoanh vùng sẵn hộp lỗi).
   - **Trên bộ `2.000` ảnh 6-class với dàn `YOLO26m-DA + RT-DETR-l` (`92,825` boxes):** Nâng `Error Recall@20%` từ `62.00%` (model đơn) lên **`73.59%`** (`+11.59%`, `Precision@20% = 71.75%`).
2. **Hiệu quả Ngân sách Linh hoạt (`Multi-Budget Curve`):**
   - `Top 10% (200 ảnh)` $\rightarrow$ bắt **`48.20%`** lỗi (`Lift 4.82x`, tiết kiệm `94.33%` giờ công).
   - `Top 20% (400 ảnh)` $\rightarrow$ bắt **`70.62% – 71.13%`** lỗi (`Lift 3.56x`, tiết kiệm `88.13%` giờ công).
   - `Top 30% (600 ảnh)` $\rightarrow$ bắt **`82.22%`** lỗi (`Safety Recall = 85.14%`, tiết kiệm `81.48%` giờ công).
   - `Top 40% (800 ảnh)` $\rightarrow$ bắt **`88.66%`** lỗi (`Safety Recall = 93.24%`).
   - `Smart Auto-Stop` tự động đề xuất dừng tại **`Top 48.7%` (Hạng `#974`)** khi đã tóm gọn `> 91%` lỗi.
3. **Độ phủ 12 Bộ Bắt Lỗi:** Tỷ lệ tóm gọn trung bình trên cả 12 nhóm lỗi đạt **`87.2%` ở Top 20%** và **`93.6%` ở Top 30%** (trong đó nhóm lỗi hình học, tốc độ gán và Pre-label Diff đạt `90.9% – 100%`).
4. **Chuyên đề Cross-Domain Adaptation (Train chỉ trên ảnh Ban ngày $\rightarrow$ Chấm mù trên tập Đêm & Mưa/Tuyết):**
   - Không có DA: `47.57%` $\rightarrow$ Có Unsupervised DA ($t_{c,d} + w_{\text{DA}}$): **`50.19%` (`+2.62%`)** $\rightarrow$ Có Active DA (`DA + Online HITL`): **`55.81%` (`+8.24%`)**, `Safety Recall` nhảy vọt từ `63.46%` lên **`71.15%`**.
5. **Tốc độ phản hồi thực tế trên MacBook Intel i5 8GB RAM:**
   - Sửa nhãn trên Web + chấm lại 12 bộ bắt lỗi + cập nhật hàng đợi Active Learning 2.000 ảnh: **`~42 – 70 ms` / thao tác**.

---

## 5. Bản Đồ Cấu Trúc Thư Mục, Dữ Liệu Thật & Lệnh Chạy Hệ Thống

### Cây thư mục chính tại `/Users/macintoshhd/Documents/Build_phase`
```text
Build_phase/
├── configs/config.yaml                     # Toàn bộ ngưỡng 12 detectors, trọng số an toàn ADAS, cấu hình Triage & CVAT
├── data/                                   # (Git-ignored) Chứa toàn bộ dữ liệu thật 2.000 ảnh & Parquet dự đoán
│   ├── bdd100k_6class_yolo26m_complete.zip # Gói gốc 2.000 ảnh 6-class (1500 train/200 val/300 test) của 5 thành viên nhóm
│   ├── team_6class_2k/                     # Thư mục giải nén 2.000 ảnh HD 1280x720 + XML/JSON của 5 thành viên
│   ├── annotations_team_6class_2k.json     # Chỉ mục gộp 2.000 ảnh 5 thành viên (kèm thông số quang học brightness/glare/blur)
│   ├── vinh_da_ensemble_predictions.parquet# 92.825 boxes dự đoán thật từ YOLO26m-DA + RT-DETR-l (5-View + 2x2 SAHI)
│   ├── images_subset_2k/                   # 2.000 ảnh HD 1280x720 tập BDD100K Val dùng cho Benchmark đối chứng
│   ├── annotations_clean.json              # Nhãn sạch gốc của 2.000 ảnh Val
│   ├── annotations_noisy_eval.json         # Nhãn kiểm định có Ground-Truth lỗi của 2.000 ảnh Val
│   ├── ground_truth_errors.json            # Đáp án lỗi Ground-Truth để tính Recall@K, Lift@K chính xác
│   └── bang_single_yolo26m_predictions.parquet # 50.885 boxes từ model YOLO26m đơn cơ sở của Bằng
├── notebooks_cloud/
│   └── M13_Colab_2K_DA_Ensemble_AutoResume.ipynb # Notebook Colab train YOLO26m-DA + RT-DETR-l + Temp Scaling + 5-View SAHI
├── src/
│   ├── schemas.py & config.py              # Dataclasses cốt lõi (FrameRecord, BBoxAnnotation, ModelPrediction, SuspectRegion...)
│   ├── data/                               # bdd100k_parser.py, error_simulator.py, real_coco_runner.py
│   ├── signals/                            # 12 Bộ Bắt Lỗi: extractor.py, cccl_confident_learning.py, model_disagreement.py,
│   │                                       # geometry_rules.py, domain_adaptation.py, prelabel_diff.py, scene_and_telemetry.py
│   ├── ranker/                             # meta_ranker.py (Dual-Mode GBDT+LogReg), active_learning.py (<50ms HITL), triage_queue.py
│   ├── cvat_bridge/                        # client.py (CVAT 1.1 XML import/export) & live_sync.py (2-way cvat_sdk API sync)
│   ├── inference/local_detector.py         # Chạy inference model .pt/.onnx cục bộ (TTA + SAHI)
│   └── api/                                # Tầng Backend Production: server.py (FastAPI), state.py (Workspace & Live Rescorer), schemas.py
├── web/                                    # Tầng Frontend Production: React 18 + TypeScript + Vite + Tailwind + Shadcn Zinc
│   └── src/
│       ├── api/client.ts & types/qc.ts
│       ├── components/layout/              # AppSidebar.tsx, TopHeaderBar.tsx, KpiStrip.tsx
│       ├── components/editor/              # BoundingBoxStage.tsx (8-Handle Box Editor), DefectActionPanel.tsx
│       └── pages/                          # TriageWorkstationPage, QueueDataTablePage, DetectorAnalyticsPage, PrelabelDiffPage, CvatSyncUploadPage
├── scripts/
│   ├── run_webapp.sh                       # Lệnh khởi chạy 1-Click cho Web App Production (port 8000) hoặc --dev (5173 + 8000)
│   └── evaluate_m13_project_readiness.py   # Kịch bản chạy tổng nghiệm thu 9 hạng mục -> xuất outputs/M13_FINAL_EVALUATION_SCORECARD.md
├── outputs/                                # Báo cáo nghiệm thu, CSV kết quả thực nghiệm, model ranker & overlay sửa nhãn Web
└── tests/                                  # 11 file test pytest (41 tests tổng cộng, bao gồm test_fastapi_webapp.py)
```

### Lưu trữ trên Google Drive của Vinh
- Thư mục Google Drive **`SpotlightQC_M13`** (`https://drive.google.com/drive/folders/1VYEkV_CcY6rbYGbkJC93HGvNHfr9qwjL`, đã dọn sạch ~6 GB file tạm thừa) đang giữ an toàn các tài nguyên gốc quan trọng:
  - `bdd100k_6class_yolo26m_complete.zip` (`127 MB`)
  - Trọng số đã train xong trên Colab: `M13_Runs/vinh_da_ensemble_2k/checkpoints/yolo26m_da/best.pt` (`44 MB`), `M13_Runs/vinh_da_ensemble_2k/checkpoints/rtdetr_l_verifier/best.pt` (`66.3 MB`), `domain_temperatures.json`, và `handoff_for_vinh/model_predictions.parquet`.

### Các lệnh vận hành chuẩn (chạy tại `/Users/macintoshhd/Documents/Build_phase`)
```bash
# 1. Khởi chạy Web App thực tế (tự động phục vụ cả API lẫn React UI tại http://127.0.0.1:8000):
bash scripts/run_webapp.sh

# 2. Chế độ lập trình sửa giao diện nóng (FastAPI :8000 + Vite HMR :5173):
bash scripts/run_webapp.sh --dev

# 3. Chạy toàn bộ 41 bài kiểm thử tự động (Unit + Integration + FastAPI Web E2E):
.venv/bin/pytest -q

# 4. Chạy lại kịch bản tổng nghiệm thu 9 hạng mục đề tài M13:
.venv/bin/python scripts/evaluate_m13_project_readiness.py
```

---

## 6. Đánh Giá Thẳng Thắn: Những Điểm Còn Thiếu Sót / Hạn Chế Hiện Tại & Hướng Làm Tiếp

Để dự án đạt mức hoàn hảo tuyệt đối cả khi **đi bảo vệ đồ án trước Hội đồng/Mentor** lẫn khi **đưa vào vận hành thực tế nhóm nhiều người**, dưới đây là **6 điểm còn thiếu sót / giới hạn kỹ thuật thực tế** chưa làm hoặc có thể nâng cấp tiếp:

1. **Chưa cập nhật `README.md` gốc & Chưa đóng gói Git trên nhánh `feat/vinh-meta-ranker`:**
   - File `README.md` ở thư mục gốc hiện vẫn là nội dung cũ từ giai đoạn đầu (mô tả bản demo Streamlit và lệnh CLI cũ), chưa cập nhật sang kiến trúc mới (`YOLO26m-DA + RT-DETR-l`, 12 Bộ Bắt Lỗi, Domain Adaptation, Online Active Learning và Web App `FastAPI + React/Shadcn` trên cổng `8000`).
   - Toàn bộ code mới đang ở trạng thái uncommitted trên nhánh `feat/vinh-meta-ranker` (do tuân thủ yêu cầu của Vinh chưa commit khi chưa bảo).

2. **Chưa tải 2 file trọng số `best.pt` từ Google Drive về máy Local để chạy AI Inference trực tiếp cho ảnh mới toanh upload qua Web:**
   - Với 2 bộ `2.000` ảnh có sẵn, Web App đã có đủ `92.825` hộp dự đoán 5-View Ensemble từ `Parquet` nên cả 12/12 bộ bắt lỗi chạy cực nhanh và đầy đủ.
   - Tuy nhiên, nếu người dùng kéo-thả một gói `.zip` chứa **ảnh đường phố mới hoàn toàn** (chưa từng chạy qua Colab để xuất Parquet) vào màn hình `CVAT Sync & Upload`, thì hiện tại `ingest_uploaded_batch` trong `src/api/state.py` mới chỉ ghép predictions nếu trùng `image_id` có sẵn; với ảnh lạ hoàn toàn, nó mới kích hoạt được nhóm bộ bắt lỗi **0-AI** (Hình học, Che khuất, Cắt mép, Trùng lặp, Phối cảnh).
   - *Cách khắc phục rất gọn:* Tải file `yolo26m_da/best.pt` (`44 MB`) từ Google Drive về thư mục `models/yolo26m_da_best.pt` và nối hàm `predict_image_to_predictions` (đã viết sẵn trong `src/inference/local_detector.py`!) vào bước `ingest_uploaded_batch` để ảnh mới upload lên Web cũng được quét AI tự động.

3. **Đồng bộ ngược lên CVAT mới dừng ở `Push Issue Pins` và `Export CVAT 1.1 XML`, chưa có `1-Click Direct Shape PATCH` qua API:**
   - Hiện tại sau khi sửa bounding box trực tiếp trên Web App, muốn cập nhật nhãn mới lên `app.cvat.ai` thì người dùng bấm `Export Dataset -> CVAT for Images 1.1 (.xml)` rồi bấm `Upload Annotations` trên CVAT (hoặc bắn ghim cảnh báo `Push Slice Issues to CVAT`).
   - Nếu bổ sung thêm 1 endpoint `POST /api/cvat/push-annotations` gọi thẳng `job.update_annotations(...)` / `PUTannotations` của `cvat_sdk`, Reviewer sửa box trên Web xong bấm 1 nút là nhãn trên server CVAT tự động cập nhật đồng bộ 100% không cần xuất/nhập file XML thủ công.

4. **Trần độ chính xác của Detector khi chỉ train trên `1.500` ảnh gốc (`~67%–69% mAP50`):**
   - Theo hướng dẫn của Mentor, quy mô `2.000` ảnh đã đủ chuẩn cho phạm vi đồ án, và việc kết hợp 2 kiến trúc `YOLO26m-DA + RT-DETR-l + SAHI` đã kéo `Error Recall@20%` lên `71.1% – 73.6%`.
   - Tuy nhiên xét góc độ vật lý Computer Vision, các vật thể quá nhỏ/mờ nhòe cực hạn ở khoảng cách xa vẫn có thể bị cả 2 detector bỏ sót (khiến tỷ lệ bắt trực diện riêng lẻ của `MISSING_OBJECT` ở mức `45%`, dù `72%` ảnh chứa lỗi này vẫn được kéo vào Top 20% nhờ cộng hưởng đa tín hiệu). Nếu muốn nâng trần `Recall@20%` lên `> 82%–85%`, hướng mở rộng rõ ràng là train fine-tune trên `15.000 – 35.000` ảnh BDD100K với `imgsz=960/1280`.

5. **Thiếu một bảng Kiểm chứng Thực địa Nhỏ (`Human Spot-Check Audit ~50–100 ảnh`) trên chính bộ nhãn thật của 5 thành viên nhóm (`vinh_team_6class_2k`):**
   - Bảng số liệu `Recall@20% = 71.13%` hiện đo trên tập `eval_2k_benchmark` (dùng lỗi mô phỏng thực tế có kiểm soát để biết chính xác 100% tổng số lỗi thật ở mẫu số).
   - Trong khi đó, trên bộ `vinh_team_6class_2k` (nhãn thật 100% do `Bằng, Vinh, Châu, Thái, Giang` gán trên CVAT), Web App đã phát hiện rất nhiều ca lỗi thật sống động (gán nhầm `truck/car`, `sign/light`, sót xe ở làn xa, quên tích `occluded`...). Nếu Vinh dùng chính Web App tại `http://127.0.0.1:8000` duyệt thử **Top 50 ảnh đầu tiên** của bộ `vinh_team_6class_2k`, bấm `Confirm Defect` / `Smart Fix` và thống kê ra con số kiểu: *"Duyệt Top 50 ảnh đầu tiên trên dữ liệu gán thật của 5 thành viên nhóm, phát hiện và sửa trực tiếp được X lỗi thật (Precision thực địa đạt Y%)"* $\rightarrow$ đưa bảng này vào báo cáo/slide bảo vệ sẽ thuyết phục tuyệt đối mọi giám khảo!

6. **Tính năng đa người dùng đồng thời & Tài liệu Báo cáo / Slide Bảo vệ cuối kỳ:**
   - Web App hiện thiết kế tối ưu cho trạm làm việc cá nhân / nhóm nhỏ chạy local (lưu lịch sử sửa vào `outputs/webapp_edits_*.json`, chưa tách tài khoản đăng nhập `Login / Multi-Reviewer Lock` hay lưu SQLite/PostgreSQL khi nhiều người cùng mở 1 link sửa đồng thời).
   - Chưa soạn bộ **Báo cáo tổng kết đồ án (Word/PDF/Markdown chuẩn học thuật)**, **Slide thuyết trình bảo vệ** và **Kịch bản Demo trực tiếp 5–7 phút** trên Web App `http://127.0.0.1:8000`.
