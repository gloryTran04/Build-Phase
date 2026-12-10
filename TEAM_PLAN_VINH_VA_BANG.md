# KẾ HOẠCH PHÂN CÔNG SONG SONG & HƯỚNG DẪN CẦM TAY CHỈ VIỆC (ĐỀ TÀI M13 — SPOTLIGHTQC)

> **Thành viên thực hiện:** **Vinh** & **Bằng** (2 thành viên — Làm song song 100%, không ai phải chờ ai, không đụng file code trên Git)  
> **Repo GitHub chung:** https://github.com/gloryTran04/Build-Phase  
> **Đề tài:** `M13 — SpotlightQC: Trợ lý Phân luồng Ưu tiên & Khoanh vùng Rủi ro Nhãn Đa Tín Hiệu tích hợp CVAT cho dữ liệu BDD100K`

---

## 1. NGUYÊN TẮC VÀNG ĐỂ 2 NGƯỜI LÀM SONG SONG KHÔNG BAO GIỜ VƯỚNG NHAU

Sai lầm phổ biến nhất của nhóm 2 người là: *"Người B phải ngồi chơi đợi Người A tải dữ liệu và train xong model AI mất mấy ngày mới có cái làm tiếp"*.  
Với kiến trúc **SpotlightQC**, chúng ta cắt đôi dự án thành **2 đường ray độc lập hoàn toàn** ngay từ Ngày 1 nhờ **Bộ dữ liệu giả lập có sẵn trong MVP** và **Hợp đồng 3 File giao tiếp chuẩn**:

| Hạng mục | 👤 **VINH (Core Ranking Engine & Web App Lead)** | 👤 **BẰNG (Data, Cloud AI Training & CVAT Pilot Lead)** |
| :--- | :--- | :--- |
| ** Vai trò cốt lõi** | Phụ trách "Bộ não" 4 luồng tín hiệu, Model xếp hạng `GBDT Meta-Ranker`, Giao diện Web `SpotlightQC`, Kiểm thử `pytest` & Báo cáo Benchmark. | Phụ trách Dữ liệu thật `BDD100K`, Fine-tune `YOLOv11m` + Quét `SAHI` trên Kaggle GPU, Dựng Project thật trên `app.cvat.ai` & Bấm giờ Pilot thực tế. |
| **Chạy trên đâu?** | Trực tiếp trên **MacBook cá nhân** (chạy siêu nhẹ `< 1GB RAM`, mất ~15 giây/lần chạy). | **Kaggle Notebook (GPU T4 miễn phí 30h/tuần)** + Trình duyệt web **`app.cvat.ai`**. |
| **Thư mục sở hữu riêng (Không đụng nhau trên Git)** | `src/signals/`, `src/ranker/`, `src/evaluation/`, `src/visualizer.py`, `app/streamlit_app.py`, `configs/`, `tests/` | `notebooks_cloud/`, `src/cvat_bridge/`, `data/pilot_cvat_logs/` |
| **Nhánh Git làm việc** | `git checkout -b feat/vinh-engine-ui` | `git checkout -b feat/bang-cloud-cvat` |
| **Tại sao làm song song được ngay từ Phút 1?** | Vinh dùng ngay bộ 500 frames mô phỏng sẵn có để tinh chỉnh thuật toán, tối ưu UI và viết bài test mà **không cần đợi Bằng**. | Bằng lên Kaggle train `YOLOv11m`, quét `SAHI` trên 2.000 ảnh thật và tạo Job trên `app.cvat.ai` mà **không cần đợi Vinh sửa UI**. |

---

## 2. "HỢP ĐỒNG GIAO TIẾP 3 FILE" (ĐIỂM KHỚP LEGO GIỮA BẰNG VÀ VINH)

Khi Bằng chạy xong trên Kaggle và CVAT, Bằng chỉ cần gửi cho Vinh **đúng 3 món đồ** theo đúng tên và định dạng đã khóa cứng sẵn trong code. Vinh chép vào thư mục `data/` trên máy mình là **khớp 100% trong 10 giây, không phải sửa 1 dòng code nào**:

1. **`bdd100k_m13_subset_2k.zip`** *(gồm thư mục ảnh `images_subset_2k/` + file nhãn gốc `annotations_clean.json` đúng chuẩn BDD100K).*
2. **`model_predictions.parquet`** *(file dự đoán nhẹ ~15MB kết hợp cả `full` và `sahi`, gồm đúng các cột: `image_id, pred_id, category, x1, y1, x2, y2, confidence, source, class_probs_json`).*
3. **Thông tin Job trên `app.cvat.ai`:** Gồm `Task ID`, `Job ID` và file xuất nhãn `cvat_export_pilot.xml` (định dạng `CVAT for Images 1.1`).

---

## 3. CÔNG VIỆC CHI TIẾT & HƯỚNG DẪN TỪNG BƯỚC CHO BẰNG (DATA, CLOUD AI & CVAT)

### Bước B0: Kéo Repo về máy để xem code mẫu đã chuẩn bị sẵn
```bash
git clone https://github.com/gloryTran04/Build-Phase.git
cd Build-Phase
git checkout -b feat/bang-cloud-cvat
```
*(Notebook cho Bằng nằm sẵn tại `notebooks_cloud/M13_Colab_Data_Train_AutoResume.ipynb`.)*

> [!IMPORTANT]
> **CẬP NHẬT:** Bước B1 + B2 + B3 nay được gộp vào **1 notebook Google Colab duy nhất**: `notebooks_cloud/M13_Colab_Data_Train_AutoResume.ipynb`.
> - Tự lưu toàn bộ tiến độ lên **Google Drive** (`MyDrive/SpotlightQC_M13/`): train lưu `last.pt` **sau mỗi epoch**, dự đoán lưu **mỗi 100 ảnh**.
> - Bị ngắt / hết GPU / lỗi giữa chừng → mở lại notebook, bấm **`Runtime → Run all`** là **chạy tiếp từ chỗ dở**, không phải làm lại từ đầu.
> - Cách dùng: mở notebook trên https://colab.research.google.com (`File → Upload notebook`), chọn `Runtime → Change runtime type → T4 GPU`, thêm Kaggle key (hướng dẫn ngay ô đầu notebook), rồi `Run all`.
> - Kết quả gửi Vinh nằm sẵn trong `MyDrive/SpotlightQC_M13/handoff_for_vinh/`.
> - Các script `00_`, `01_`, `02_` bên dưới là **bản cũ (để tham khảo)**.

### Bước B1: Lọc 2.000 ảnh thật đa dạng từ BDD100K trên Kaggle (Khoảng 20 phút)
- [ ] **Việc 1:** Đăng nhập https://www.kaggle.com (xác thực số điện thoại trong phần Settings của Kaggle để mở khóa **GPU T4 x2 miễn phí 30 giờ/tuần** và bật **Internet = ON**).
- [ ] **Việc 2:** Bấm `New Notebook` → ở cột bên phải mục **Input**, bấm `+ Add Input` → gõ tìm **`solesensei_bdd100k`** (Dataset của `solesensei`) → bấm dấu `+` để gắn vào Notebook (không tốn 1 giây tải mạng).
- [ ] **Việc 3:** Copy nội dung file `notebooks_cloud/01_prepare_bdd100k_subset.py` dán vào ô code trên Kaggle và bấm **Run**.
  - *Lưu ý:* Kiểm tra đường dẫn thư mục trong `/kaggle/input/...` bằng lệnh `!ls /kaggle/input` nếu tên thư mục Kaggle hơi khác một chút thì sửa lại dòng `val_labels_json` và `val_images_dir`.
- [ ] **Đầu ra cần thu được:** File nén `bdd100k_m13_subset_2k.zip` (~350–400 MB) chứa 2.000 ảnh đủ Ngày / Đêm / Mưa / Đông xe kèm `annotations_clean.json`. Tải file này về và up lên Google Drive chung gửi cho Vinh!

### Bước B2: Fine-tune Model số 1 (`YOLOv11m`) trên 10 Class chuẩn BDD100K (Khoảng 45 – 60 phút)
- [ ] **Tại sao Bằng làm bước này rất quan trọng:** YOLO gốc trên mạng không biết phân biệt `pedestrian` (người đi bộ) với `rider` (người đi xe máy/đạp). Nhờ Bằng train bước này trên tập `train` của BDD100K, hệ thống có "con mắt tham chiếu" chính chủ cực xịn!
- [ ] **Việc 1:** Mở 1 Kaggle Notebook mới (gắn dataset `solesensei_bdd100k`), ở mục **Session options** bên phải chọn:
  - `Accelerator`: **GPU T4 x2** (hoặc GPU P100)
  - `Internet`: **On**
- [ ] **Việc 2:** Ở ô đầu tiên chạy cài thư viện:
  ```python
  !pip install -q ultralytics pyarrow
  ```
- [ ] **Việc 3:** Copy toàn bộ code trong file `notebooks_cloud/00_finetune_yolo11_bdd100k.py` dán vào ô tiếp theo và bấm **Run** (code đã tự động đổi tọa độ BDD100K sang chuẩn YOLO `0..1`, dùng symlink siêu nhanh không tốn ổ cứng, và train `yolo11m.pt` trong 15 epochs trên 12.000 ảnh train).
- [ ] **Đầu ra cần thu được (Cực quý để đưa vào Slide báo cáo!):**
  1. Cục trọng số đã học xong: `/kaggle/working/runs/yolo11m_bdd100k_ref/weights/best.pt`.
  2. Tải về trọn bộ ảnh kết quả train trong thư mục `runs/yolo11m_bdd100k_ref/`: `results.png` (đường cong giảm lỗi), `confusion_matrix_normalized.png`, `val_batch0_pred.jpg`.

### Bước B3: Chạy Quét Cắt lát `SAHI` lên 2.000 ảnh kiểm thử → Xuất `model_predictions.parquet` (Khoảng 25 phút)
- [ ] **Việc 1:** Ngay trên Kaggle GPU, cài thêm `sahi`:
  ```python
  !pip install -q sahi ultralytics pyarrow
  ```
- [ ] **Việc 2:** Dùng script `notebooks_cloud/02_kaggle_detector_sahi_export.py`, trỏ `weights_path` vào đúng đường dẫn file `best.pt` vừa train xong ở Bước B2, và trỏ `images_dir` vào thư mục 2.000 ảnh ở Bước B1.
- [ ] **Việc 3:** Chạy xong tải file **`model_predictions.parquet`** (~15 MB) về gửi ngay cho Vinh! *(Nếu tiện, gửi kèm thư mục model OpenVINO đã xuất tự động).*

### Bước B4: Dựng Project thật trên `app.cvat.ai` & Bấm đồng hồ đo `Review Time Saved` (Khoảng 1.5 giờ)
- [ ] **Việc 1:** Đăng ký / đăng nhập tài khoản miễn phí tại https://app.cvat.ai.
- [ ] **Việc 2:** Tạo 1 **Project** tên `M13_BDD100K_Pilot` khai báo đúng 10 nhãn (`pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign`), mỗi nhãn thêm 2 thuộc tính Checkbox (`bool`): `occluded` và `truncated`.
- [ ] **Việc 3:** Chọn ra **200 ảnh thật** (tách làm 2 Task, mỗi Task 100 ảnh):
  - Import sẵn bộ nhãn đang chứa ~20% lỗi (dùng file XML xuất từ hàm `export_frames_to_cvat_xml` của dự án để nạp lên CVAT trong 5 giây, không phải ngồi vẽ tay từ đầu!).
  - Ghi lại `Task ID` và `Job ID` trên thanh địa chỉ trình duyệt (ví dụ: `https://app.cvat.ai/tasks/1184920/jobs/1592831`) nhắn cho Vinh điền vào `configs/config.yaml`.
- [ ] **Việc 4 (Thí nghiệm Pilot ăn điểm cao nhất):**
  - **Batch 1 (100 ảnh — Đo Baseline không dùng tool):** Bằng đóng vai Reviewer ngồi kiểm tra tuần tự từ Frame 0 → Frame 99 trên CVAT, bấm đồng hồ điện thoại ghi lại: *Tổng số phút tốn* và *Số lỗi tìm thấy*.
  - **Batch 2 (100 ảnh — Đo Pilot có SpotlightQC):** Đợi Vinh nạp dữ liệu thật xong, mở Web App `SpotlightQC` lên, chỉ bấm kiểm tra đúng **Top 20 ảnh đầu hàng đợi** qua nút nhảy thẳng sang CVAT và sửa ngay chỗ khoanh sáng. Bấm đồng hồ ghi lại: *Tổng số phút tốn* và *Số lỗi tìm thấy*!
  - Ghi kết quả vào bảng nhật ký thực nghiệm để đưa lên Slide bảo vệ!

---

## 4. CÔNG VIỆC CHI TIẾT & HƯỚNG DẪN TỪNG BƯỚC CHO VINH (ENGINE, RANKER & WEB APP)

### Bước V0: Chạy kiểm tra & Làm chủ toàn bộ bộ máy trên MacBook (Ngay Ngày 1 — không cần đợi Bằng)
```bash
cd /Users/macintoshhd/Documents/Build_phase
git checkout -b feat/vinh-engine-ui

# 1. Chạy 9 bài kiểm thử tự động đảm bảo hệ thống xanh 100%
.venv/bin/pytest -v

# 2. Chạy pipeline chấm điểm & benchmark mẫu
.venv/bin/python -m src.cli --frames 500

# 3. Mở Web App SpotlightQC lên trình duyệt để trải nghiệm trực tiếp
.venv/bin/streamlit run app/streamlit_app.py
```

### Bước V1: Tinh chỉnh "Bộ não" 4 Luồng Tín hiệu & Cấu hình Nghiệp vụ (`src/signals/` & `configs/config.yaml`)
- [ ] **Việc 1:** Đọc nắm vững và tinh chỉnh các ngưỡng nghiệp vụ trong `configs/config.yaml`:
  - `safety_weights`: Đảm bảo nhóm liên quan tính mạng (`pedestrian: 2.2`, `rider: 2.1`, `motorcycle/bicycle: 1.8`) luôn được ưu tiên cao nhất.
  - `weather_lighting_threshold_shift`: Hiệu chỉnh mức tăng ngưỡng tin cậy khi trời tối (`night`) và mưa (`rainy`) để triệt tiêu báo giả.
- [ ] **Việc 2:** Kiểm tra và bổ sung thêm các trường hợp biên trong `src/signals/geometry_rules.py` (luật che khuất `occluded`, chạm mép `truncated`, vẽ đúp `IoU > 0.72`, phối cảnh đường chân trời) và `src/signals/model_disagreement.py`.
- [ ] **Việc 3:** Viết câu chữ Tiếng Việt trong `message_vi` thật tự nhiên, ngắn gọn, đọc lên hiểu ngay cho Reviewer.

### Bước V2: Ráp Dữ liệu Thật của Bằng vào Máy Mac & Train lại `GBDT Meta-Ranker` (Mất 5 phút khi có file của Bằng!)
- [ ] **Việc 1:** Khi Bằng gửi `bdd100k_m13_subset_2k.zip` và `model_predictions.parquet` sang:
  - Giải nén ảnh thật vào `data/images_subset_2k/` và file nhãn gốc vào `data/annotations_clean.json`.
  - Chép `model_predictions.parquet` vào `data/model_predictions.parquet`.
- [ ] **Việc 2:** Bổ sung tuỳ chọn `--use-real-data` nhỏ trong `src/cli.py` (nếu `data/annotations_clean.json` của ảnh thật đã có sẵn thì nạp thẳng thay vì sinh dữ liệu mô phỏng, rồi chạy `inject_realistic_human_errors` tạo tập đánh giá chuẩn và train lại `SpotlightQCMetaRanker` bằng 5-Fold Cross-Validation).
- [ ] **Việc 3:** Chạy xuất lại bảng kết quả thực nghiệm thật:
  - `outputs/BENCHMARK_REPORT.md`
  - `outputs/benchmark_comparison.csv`
  - `outputs/feature_importances.csv`
  - `outputs/ranked_review_queue.json`

### Bước V3: Hoàn thiện Giao diện Web `SpotlightQC` & Khớp nối Deep-Link CVAT thật (`app/streamlit_app.py`)
- [ ] **Việc 1:** Cập nhật đúng `default_task_id` và `default_job_id` thật trên `app.cvat.ai` do Bằng gửi vào `configs/config.yaml`. Kiểm tra bấm nút **`🚀 Mở thẳng Frame trên CVAT`** nhảy đúng tới bức ảnh tương ứng trên trình duyệt!
- [ ] **Việc 2:** Kiểm tra hiển thị vòng sáng **Spotlight Overlay** (`src/visualizer.py`) trên **ảnh chụp đường phố thật BDD100K** (đảm bảo màu sắc khung nét đứt đỏ/vàng nổi bật rõ trên cả ảnh ban ngày lẫn ảnh ban đêm).
- [ ] **Việc 3:** Test kỹ Tab 3 (**Upload trực tiếp file `.xml` xuất từ CVAT của Bằng**) để lúc lên thuyết trình trước hội đồng có thể kéo-thả file CVAT XML chấm điểm trực tiếp ngay trước mặt giám khảo!

### Bước V4: Săn "Top 5 Ca Bắt Lỗi Đắt Giá Nhất" & Đóng gói Slide / Báo cáo
- [ ] **Việc 1:** Mở Web App duyệt qua Top 30 ảnh đầu bảng trên tập ảnh thật BDD100K, chụp màn hình (Screenshot) 5 ví dụ ấn tượng nhất:
  1. Ca bắt được **người đi bộ trong bóng tối** bị bỏ sót (nhờ SAHI).
  2. Ca bắt được **nhầm lẫn `rider` ↔ `pedestrian`** (nhờ Cleanlab Margin).
  3. Ca bắt được **quên tích cờ `occluded`** khi 2 ô tô che nhau (nhờ Luật Hình học).
  4. Ca **không bị mắc bẫy lóa đèn trời mưa** trong khi YOLO thường bị báo giả.
  5. *(Điểm cộng cực lớn)*: Bất kỳ bức ảnh nào mà SpotlightQC phát hiện ra **chính bộ nhãn gốc BDD100K của Đại học Berkeley cũng gán sót vật thể thật**!
- [ ] **Việc 2:** Chạy `.venv/bin/pytest -v` lần cuối, gộp nhánh (`git merge`) của Vinh và Bằng lên `main`.

---

## 5. LỊCH TRÌNH PHỐI HỢP 7 NGÀY (TIMELINE CHẠY SONG SONG)

| Ngày | Công việc của **VINH** (Trên MacBook) | Công việc của **BẰNG** (Trên Kaggle & CVAT) | Điểm đồng bộ cuối ngày (10 phút) |
| :---: | :--- | :--- | :--- |
| **Ngày 1** | Chạy mượt MVP local, nắm vững code 4 luồng tín hiệu & Web UI, đẩy code MVP chuẩn lên GitHub. | Mở Kaggle gắn `BDD100K`, chạy `Script 01` lọc gói 2.000 ảnh thật `.zip` (~380MB). | Bằng gửi link Google Drive gói ảnh 2.000 tấm cho Vinh. |
| **Ngày 2** | Tinh chỉnh trọng số An toàn ADAS, câu giải thích Tiếng Việt & giao diện vẽ Spotlight cho ảnh thật. | Chạy `Script 00` trên Kaggle GPU T4 fine-tune `YOLOv11m` (15 epochs) trên 10 class BDD100K. | Bằng chụp biểu đồ kết quả train `mAP` khoe nhóm! |
| **Ngày 3** | Chuẩn bị chế độ nạp dữ liệu thật (`--use-real-data`) & kiểm tra bộ test `pytest`. | Chạy `Script 02` quét `YOLOv11m + SAHI` trên 2.000 ảnh → Xuất `model_predictions.parquet`. | **Mốc ghép #1:** Bằng gửi file `.parquet` (~15MB) sang cho Vinh! |
| **Ngày 4** | Cắm ảnh thật + `.parquet` thật của Bằng vào máy Mac → Train lại `GBDT Ranker`, xuất bảng `Recall@20%` thật! | Lên `app.cvat.ai` dựng Project 10 class, tạo 2 Jobs (mỗi Job 100 ảnh thật) từ file XML. | **Mốc ghép #2:** Bằng gửi `Task ID / Job ID` thật cho Vinh gắn vào App. |
| **Ngày 5** | Đánh bóng Web App với link CVAT thật, lọc chụp màn hình "Top 5 ca bắt lỗi đắt giá nhất". | Thực hiện bấm đồng hồ đo thật **Job 1 (Duyệt kiểu cũ 100%)** vs **Job 2 (Duyệt Top 20% qua SpotlightQC)**. | Gom đủ 2 con số vàng: **`Error Recall@20%`** và **`Review Time Saved`**! |
| **Ngày 6** | Ghép nhánh Git lên `main`, hoàn thiện `README.md` & phần Phương pháp / Kiến trúc trên Slide. | Hoàn thiện phần Thực nghiệm dữ liệu, quá trình Train YOLO + SAHI & Kết quả Pilot CVAT trên Slide. | Duyệt thử toàn bộ luồng Demo trên máy. |
| **Ngày 7** | **Tổng duyệt thuyết trình 2 người** + Quay sẵn 1 video dự phòng 45 giây (phòng rớt mạng hội trường). | **Tổng duyệt thuyết trình cùng Vinh**, chuẩn bị trả lời câu hỏi phản biện về Data & CVAT. | Tự tin đi bảo vệ! |

---

## 6. KỊCH BẢN CHIA PHẦN THUYẾT TRÌNH 50–50 KHI BẢO VỆ

Để cả 2 anh em đều tỏa sáng và nắm chắc phần mình làm khi thầy cô hỏi xoáy:
- **Phần 1 (Bằng trình bày — 40% thời lượng đầu):**
  1. Nỗi đau thực tế của đội Data/QC trên CVAT (mỏi mắt tuần tự, bốc thăm 20% lọt lỗi, bão báo giả trời mưa/tối).
  2. Quy trình chuẩn bị dữ liệu thật `BDD100K`, tại sao phải Fine-tune `YOLOv11m` tách biệt `pedestrian`/`rider` kết hợp cắt lát vật thể nhỏ `SAHI`.
  3. Thiết lập môi trường thực chiến trên `app.cvat.ai` và quy trình đo bấm giờ thực tế.
- **Phần 2 (Vinh trình bày & Live Demo — 60% thời lượng sau):**
  1. Kiến trúc "Bộ não" 4 luồng tín hiệu (Model hiệu chuẩn + Luật hình học không cần AI bắt lỗi `occluded` + Độ khó quang học + Tốc độ gán & Trọng số an toàn xe tự lái) + Mô hình `GBDT Meta-Ranker`.
  2. **Live Demo trực tiếp trên Web App `SpotlightQC`:** Mở ảnh thật có vòng sáng Spotlight → Đọc thẻ lý do Tiếng Việt → Bấm 1 nút nhảy thẳng sang đúng Frame trên `app.cvat.ai` → Demo nút khử báo giả 1-Click & Thanh trượt Điểm dừng thông minh.
  3. Chiếu bảng kết quả đối chứng `Baseline → Pilot` (`Recall@20%` tăng gấp >4 lần ngẫu nhiên, tiết kiệm >70% thời gian review).
