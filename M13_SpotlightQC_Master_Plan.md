# TÀI LIỆU ĐỊNH HƯỚNG & KẾ HOẠCH TRIỂN KHAI CHI TIẾT ĐỀ TÀI M13

> **Mã đề:** `M13` — *Reviewer Prioritization Assistant* (Khối: Annotation & QC | Mức độ: **Nâng cao**)  
> **Tên đề tài chính thức:**  
> 🇻🇳 **SpotlightQC: Hệ thống Phân luồng Ưu tiên & Khoanh vùng Rủi ro Nhãn Đa Tín Hiệu tích hợp CVAT cho Dữ liệu Giao thông Xe tự lái (BDD100K)**  
> 🇬🇧 **SpotlightQC: Multi-Signal Explainable Review Triage & Defect Pinpointing Assistant with CVAT Integration for ADAS Datasets**

---

## MỤC LỤC
1. [Tổng quan Đề tài: Chúng ta làm cái gì và để làm gì?](#1-tổng-quan-đề-tài-chúng-ta-làm-cái-gì-và-để-làm-gì)
2. [Giải phẫu "Nỗi đau thật" của Đội Data / QC & Cách SpotlightQC giải quyết](#2-giải-phẫu-nỗi-đau-thật-của-đội-data--qc--cách-spotlightqc-giải-quyết)
3. [Kiểm tra Cấu hình Máy Hiện Tại Của Bạn & Kiến trúc Triển khai Không Lag](#3-kiểm-tra-cấu-hình-máy-hiện-tại-của-bạn--kiến-trúc-triển-khai-không-lag)
4. [Chiến lược Lấy Dữ liệu BDD100K & Tạo Tập Kiểm thử Lỗi Thực tế](#4-chiến-lược-lấy-dữ-liệu-bdd100k--tạo-tập-kiểm-thử-lỗi-thực-tế)
5. [Thiết kế Kỹ thuật Chuyên sâu: "Bộ não" Chấm điểm & Giải thích Lý do](#5-thiết-kế-kỹ-thuật-chuyên-sâu-bộ-não-chấm-điểm--giải-thích-lý-do)
6. [Hình dung Sản phẩm Đầu ra (Giao diện Web & Tích hợp CVAT)](#6-hình-dung-sản-phẩm-đầu-ra-giao-diện-web--tích-hợp-cvat)
7. [Phương pháp Đo lường Chỉ số Bắt buộc (Baseline → Pilot)](#7-phương-pháp-đo-lường-chỉ-số-bắt-buộc-baseline--pilot)
8. [Tech Stack & Cấu trúc Thư mục Dự án](#8-tech-stack--cấu-trúc-thư-mục-dự-án)
9. [Lộ trình Triển khai Từng Bước (Step-by-Step Execution Plan)](#9-lộ-trình-triển-khai-từng-bước-step-by-step-execution-plan)
10. [Quản trị Rủi ro & Phương án Dự phòng (Plan B)](#10-quản-trị-rủi-ro--phương-án-dự-phòng-plan-b)

---

## 1. Tổng quan Đề tài: Chúng ta làm cái gì và để làm gì?

### 1.1. Yêu cầu gốc của đề bài M13
| Hạng mục | Yêu cầu từ Catalogue | Cách SpotlightQC đáp ứng & vượt kỳ vọng |
| :--- | :--- | :--- |
| **Bài toán cốt lõi** | Ưu tiên ảnh/frame có nguy cơ sai cao thay vì review đều 100%. | Chấm điểm rủi ro đa chiều (AI + Luật hình học + Độ khó ảnh + Độ nguy hiểm ADAS) để dồn 80–85% lỗi thật vào Top 20% đầu hàng đợi. |
| **Dữ liệu** | `BDD100K` (Dữ liệu camera hành trình xe tự lái). | Khai thác trọn vẹn 10 class giao thông + thuộc tính thời tiết/ngày-đêm + cờ che khuất (`occluded`), cắt xén (`truncated`). |
| **Đầu ra bắt buộc** | **Ranked review queue + Lý do score**. | Web App hiển thị Hàng đợi ưu tiên + **Khoanh sáng (Spotlight) đúng tọa độ/box nghi sai** + Lý do Tiếng Việt tường minh + **Nút nhảy 1-click vào đúng Frame trên CVAT**. |
| **Chỉ số đo** | **Recall lỗi trong top 20%**, **Review time saved** (Baseline → Pilot). | Vừa có Benchmark định lượng trên 2.000 ảnh, vừa có Pilot bấm giờ thực tế trên CVAT chứng minh tiết kiệm 60%–70% thời gian QC. |

### 1.2. Tóm tắt sản phẩm trong 30 giây (Dễ hiểu nhất)
Hãy tưởng tượng đội gán nhãn vừa làm xong **1.000 tấm ảnh giao thông** trên phần mềm **CVAT** vào tối thứ 6. Sáng thứ 7 phải giao dữ liệu sạch cho đội huấn luyện AI, nhưng người kiểm duyệt (Reviewer/QC) **chỉ đủ thời gian kiểm tra 200 ảnh (20%)**.
- **Nếu làm kiểu cũ:** Kiểm tra từ ảnh 1 đến ảnh 200 rồi mệt quá nghỉ, hoặc bốc đại ngẫu nhiên 200 ảnh $\rightarrow$ **Bỏ lọt ~80% số lỗi** sang tập train làm hỏng mô hình xe tự lái.
- **Khi có SpotlightQC:** Hệ thống quét toàn bộ 1.000 ảnh kèm nhãn vừa gán trong vài giây, sắp xếp lại thành một **Danh sách ưu tiên từ Nguy cơ lỗi cao nhất xuống thấp nhất**. Khi Reviewer mở ảnh đứng Top 1 lên, hệ thống **chiếu đèn khoanh tròn sẵn** vào góc tối bên phải và báo: *"Nghi bỏ sót 1 người đi bộ (89%) và Box #4 bị che khuất 50% nhưng quên tích cờ Occluded"*, kèm nút bấm mở thẳng Frame đó trên CVAT để sửa trong 5 giây!

### 1.3. Tại sao cách làm của chúng ta khác biệt hoàn toàn với một đồ án trung bình?
> [!IMPORTANT]
> Vì mã đề M13 có 2 đội cùng chọn và thuộc mức **Nâng cao**, nếu chỉ lấy 1 model YOLO chạy rồi so lệch với nhãn người thì sẽ rơi vào "bẫy báo giả" và rất nhạt nhòa. Bảng dưới đây là ranh giới giúp đề tài của bạn ăn điểm tuyệt đối:

| Tiêu chí | Cách làm thông thường (Dễ thất bại thực tế) | SpotlightQC (Hướng đi của chúng ta) |
| :--- | :--- | :--- |
| **Cơ chế phát hiện** | Chỉ so nhãn người với 1 model YOLO duy nhất. | **4 luồng tín hiệu kết hợp:** Model hiệu chuẩn + Cắt lát vật thể nhỏ (SAHI) + Luật hình học phối cảnh + Độ khó quang học & Tốc độ gán. |
| **Xử lý ảnh ban đêm / mưa** | YOLO đoán sai rồi **đổ oan** cho người gán là vẽ thừa (Báo giả ngập tràn). | Hiệu chuẩn ngưỡng tin cậy theo điều kiện thời tiết/ánh sáng + kiểm chứng chéo để **chống báo giả**. |
| **Loại lỗi bắt được** | Chỉ biết lệch số lượng box. | Bắt đủ **5 nhóm lỗi chuẩn QC**: Sót vật thể (`Missing`), Nhầm class (`Wrong class`), Vẽ lệch biên (`Loose/Tight box`), Vẽ trùng/dư (`Duplicate/Ghost`), và **Sai thuộc tính (`Occluded`)**. |
| **Mức độ ưu tiên** | Lỗi lệch 3px ở biển báo xa = Lỗi sót người đi bộ sát mũi xe. | Nhân **Trọng số An toàn Xe tự lái (ADAS Safety Severity)**: Lỗi liên quan tính mạng (người đi bộ, xe máy gần đầu xe) luôn nổi lên đầu bảng. |
| **Giải thích (`Lý do score`)** | Chỉ hiện con số chung chung `Risk = 0.85` cho cả bức ảnh 30 chiếc xe. | **Khoanh vùng tận tọa độ `(x, y)` / ID của Box** kèm câu giải thích Tiếng Việt rõ ràng tại sao nghi sai. |
| **Hỗ trợ Quản lý (QC Lead)** | Không biết bao giờ thì dừng review được. | Có **Thanh trượt Ngân sách Thời gian & Gợi ý Điểm dừng An toàn (Smart Stopping)**. |

---

## 2. Giải phẫu "Nỗi đau thật" của Đội Data / QC & Cách SpotlightQC giải quyết

Khi bảo vệ đồ án hoặc nói chuyện với các anh/chị làm Data Operations thực tế, bạn chỉ cần nêu đúng 5 nỗi đau này là họ gật đầu ngay lập tức:

1. **Nỗi đau 1 — Hội chứng "Mù tạm thời do mỏi mắt" (Reviewer Cognitive Fatigue):**
   - *Thực tế:* Duyệt tuần tự Frame 1 $\rightarrow$ Frame 500 trên đường cao tốc vắng xe khiến não rơi vào trạng thái bấm `Next` theo quán tính. Đến Frame 501 là ngã tư trời mưa có 20 xe máy chen chúc, Reviewer lướt sót luôn 3 lỗi nặng.
   - *Giải pháp SpotlightQC:* Đưa những ca "khó nhằn và nghi sai cao nhất" lên đầu ca làm việc khi mắt và não Reviewer đang tỉnh táo 100%.
2. **Nỗi đau 2 — Bắt lỗi trong ảnh đông xe như "Mò kim đáy bể":**
   - *Thực tế:* Một bức ảnh BDD100K nội đô giờ tan tầm có 25–40 bounding boxes chồng chéo. Biết ảnh có lỗi mà không biết lỗi nằm ở góc nào thì đọc hết 40 cái box cũng mất đứt 2 phút/ảnh.
   - *Giải pháp SpotlightQC:* Chế độ **Spotlight Overlay** làm tối nhẹ nền ảnh và chiếu sáng đúng khu vực/box có vấn đề $\rightarrow$ giảm thời gian tìm lỗi từ 90 giây xuống còn **3–5 giây**.
3. **Nỗi đau 3 — Sót vật thể nhỏ ở xa (False Negatives) làm hỏng Model AI:**
   - *Thực tế:* Annotator rất hay bỏ quên đèn giao thông (`traffic light`), biển báo (`traffic sign`) hoặc người đi bộ nhỏ xíu ở xa. Nếu tập train thiếu nhãn của các vật thể này, model học nhầm chúng là "nền đường" (background) — cực kỳ nguy hiểm cho xe tự lái.
   - *Giải pháp SpotlightQC:* Tích hợp kỹ thuật **SAHI (Slicing Aided Hyper Inference)** cắt ảnh gốc 1280×720 thành các ô cửa sổ phóng đại để truy quét riêng những vật thể nhỏ mà mắt người và model thường đều hay bỏ sót.
4. **Nỗi đau 4 — Cặp nhãn "anh em sinh đôi" gây tranh cãi liên miên:**
   - *Thực tế:* Trong BDD100K, người mới gán cực kỳ hay nhầm: `pedestrian` (người đi bộ) vs `rider` (người ngồi trên xe đạp/xe máy), `car` (SUV/bán tải) vs `truck` (xe tải nhỏ), `bus` vs `truck`.
   - *Giải pháp SpotlightQC:* Xây dựng **Ma trận Nhầm lẫn Đặc thù (Confusion Pair Detector)** đo độ giằng co xác suất (Margin/Entropy) giữa đúng các cặp dễ lẫn này để cảnh báo đích danh.
5. **Nỗi đau 5 — Áp lực Deadline chốt Batch ("Còn 45 phút nữa họp bàn giao, duyệt tới đâu thì dừng?"):**
   - *Thực tế:* QC Lead luôn bị kẹp giữa tiến độ và chất lượng, không có số liệu để quyết định duyệt tiếp hay dừng lại nộp bài.
   - *Giải pháp SpotlightQC:* Cung cấp **Đường cong Ước lượng Lỗi tích lũy** và cảnh báo **Điểm dừng An toàn** khi 25–30 ảnh liên tiếp trong hàng đợi không còn phát hiện lỗi thực sự.

---

## 3. Kiểm tra Cấu hình Máy Hiện Tại Của Bạn & Kiến trúc Triển khai Không Lag

### 3.1. Kết quả kiểm tra phần cứng thực tế máy của bạn
Mình đã kiểm tra trực tiếp thông số phần cứng trên máy Mac bạn đang dùng:
- **CPU:** `Intel(R) Core(TM) i5-8259U @ 2.30GHz` (4 nhân / 8 luồng — dòng MacBook Pro Intel, đồ họa tích hợp Intel Iris Plus, **không có GPU rời NVIDIA CUDA**).
- **RAM:** **`8 GB`** (Đây là thông số quan trọng nhất cần lưu ý khi thiết kế hệ thống!).
- **Hệ điều hành:** `macOS Sonoma 14.5`.
- **Ổ cứng trống:** **`151 GB` khả dụng** trên tổng 466 GB (Rất thoải mái cho dữ liệu đã chọn lọc!).
- **Công cụ đã cài sẵn:** `Python 3.11`, `Git`, `Docker Desktop`.

### 3.2. Câu trả lời thẳng thắn: Máy bạn có đủ làm đề tài M13 (Nâng cao) này không?
> [!TIP]
> **KẾT LUẬN: MÁY BẠN ĐỦ SỨC LÀM 100% ĐỀ TÀI NÀY MƯỢT MÀ TỪ ĐẦU ĐẾN CUỐI (VỚI CHI PHÍ 0 ĐỒNG)** — **NHƯNG** bắt buộc phải đi theo **Kiến trúc Lai (Hybrid Cloud–Local)** bên dưới và tuyệt đối tránh **3 "cái bẫy gây treo máy"** sau đây:

1. ❌ **Cái bẫy 1 — KHÔNG bật CVAT Server bằng Docker trực tiếp trên máy Mac 8GB RAM:**
   - Dù máy bạn có cài Docker, nhưng bộ CVAT Docker gốc gồm 7–8 containers (Postgres, Redis, ClickHouse, Worker, Traefik...) sẽ ngốn ngay **4.5 GB – 5.5 GB RAM**, cộng thêm macOS và trình duyệt Chrome là máy bạn sẽ tràn RAM (Swap), nóng ran và đơ cứng.
   - ✅ **Cách làm thông minh:** Sử dụng **CVAT Cloud chính chủ miễn phí tại `https://app.cvat.ai`** (hoặc Server CVAT chung của ban tổ chức nếu có). Máy bạn chỉ gọi API qua thư viện nhẹ `cvat-sdk` — **tốn 0 MB RAM cho server CVAT!**
2. ❌ **Cái bẫy 2 — KHÔNG chạy huấn luyện AI hoặc quét SAHI hàng ngàn ảnh bằng CPU trên máy Mac:**
   - Chạy cắt lát SAHI trên 2.000 ảnh bằng CPU Intel i5 sẽ mất nhiều giờ và quạt kêu rất to.
   - ✅ **Cách làm thông minh:** Chạy bước trích xuất dự đoán AI nặng trên **Kaggle Notebooks (miễn phí 30 giờ GPU đôi Tesla T4 mỗi tuần)** hoặc **Google Colab T4 Free**. Quét xong 2.000–5.000 ảnh trên GPU T4 chỉ mất **~10–15 phút**, xuất ra 1 file kết quả `.parquet` / `.json` chỉ nặng **~15 MB** tải về máy Mac!
3. ❌ **Cái bẫy 3 — KHÔNG tải trọn bộ BDD100K nguyên bản hàng trăm GB về máy:**
   - ✅ **Cách làm thông minh:** Trên Kaggle đã có sẵn bộ BDD100K public (chỉ bấm 1 nút `Add Input` là dùng ngay không tốn 1 giây tải mạng). Còn trên máy Mac của bạn, chỉ tải đúng **Tập làm việc tinh gọn (2.000 – 3.000 ảnh ≈ 450 MB)** để hiển thị lên Web App và demo cực nhanh!

### 3.3. Sơ đồ Kiến trúc Triển khai Hybrid Tối ưu cho Máy Mac 8GB RAM

```mermaid
flowchart TB
    subgraph CLOUD_GPU["☁️ TẦNG 1: KAGGLE / COLAB GPU T4 (Miễn phí - Chỉ chạy khi xử lý Batch lớn)"]
        BDD_FULL["Kho BDD100K có sẵn trên Kaggle"]
        MODEL["Fine-tune / Chạy RT-DETR hoặc YOLOv11 + SAHI"]
        EXPORT_PRED["Xuất file Dự đoán & Đặc trưng ảnh (.parquet ~15MB)"]
        BDD_FULL --> MODEL --> EXPORT_PRED
    end

    subgraph CVAT_CLOUD["🌐 TẦNG 2: APP.CVAT.AI (Cloud miễn phí - Tốn 0MB RAM máy bạn)"]
        CVAT_PROJ["Project & Jobs Gán nhãn BDD100K (200-500 ảnh Pilot)"]
        CVAT_UI["Giao diện sửa nhãn trực tiếp trên Trình duyệt"]
    end

    subgraph LOCAL_MAC["💻 TẦNG 3: MACBOOK CỦA BẠN (Intel i5 / 8GB RAM - Luôn nhẹ < 1.5GB RAM)"]
        SYNC["Module Đồng bộ CVAT SDK (Kéo nhãn người gán & Metadata)"]
        RULES["Luật Hình học, Phối cảnh & Độ khó ảnh (NumPy - chạy 3 giây)"]
        RANKER["Bộ não Xếp hạng: Cleanlab + LightGBM + SHAP (chạy < 5 giây)"]
        OPENVINO["(Tùy chọn) Model ONNX/OpenVINO nhẹ để test lẻ 1-2 ảnh mới"]
        WEBAPP["Giao diện SpotlightQC Web App (Streamlit / FastAPI)"]
    end

    EXPORT_PRED -->|Tải 1 lần về Mac| RANKER
    CVAT_PROJ <-->|REST API nhẹ| SYNC
    SYNC --> RULES --> RANKER
    OPENVINO -.-> RANKER
    RANKER --> WEBAPP
    WEBAPP -->|Click Deep-Link nhảy đúng Frame lỗi| CVAT_UI
```

> [!NOTE]
> **Mẹo cực hay riêng cho chip Intel Core i5 của máy bạn:** Nếu lúc thuyết trình trực tiếp trước hội đồng, thầy/cô đưa 1 bức ảnh mới tinh bắt chạy thử ngay trên máy mà không qua Kaggle, chúng ta xuất sẵn model ra định dạng **Intel OpenVINO** (`yolo export format=openvino`). OpenVINO được chính hãng Intel tối ưu riêng cho chip Core i5 và đồ họa Iris Plus trên máy bạn, xử lý 1 bức ảnh chỉ mất **~0.2 giây**!

---

## 4. Chiến lược Lấy Dữ liệu BDD100K & Tạo Tập Kiểm thử Lỗi Thực tế

### 4.1. Hiểu rõ dữ liệu BDD100K chúng ta sẽ dùng
**BDD100K (Berkeley DeepDrive)** là bộ dữ liệu lái xe thực tế lớn nhất thế giới (quay từ camera gắn kính lái ô tô với độ phân giải chuẩn HD `1280 × 720`). Trong bài toán Detection & QC của M13, mỗi bức ảnh đi kèm:
- **10 Class vật thể giao thông chuẩn ADAS:**
  1. `pedestrian` (Người đi bộ) — *Mức ưu tiên an toàn: Tối đa*
  2. `rider` (Người điều khiển xe 2 bánh) — *Mức ưu tiên an toàn: Tối đa*
  3. `car` (Ô tô con / SUV)
  4. `truck` (Xe tải)
  5. `bus` (Xe buýt)
  6. `train` (Tàu hỏa / Tàu điện)
  7. `motorcycle` (Xe máy)
  8. `bicycle` (Xe đạp)
  9. `traffic light` (Đèn tín hiệu giao thông) — *Rất nhỏ, hay bị bỏ sót*
  10. `traffic sign` (Biển báo giao thông) — *Rất nhỏ, hay bị bỏ sót*
- **Thuộc tính toàn cảnh ảnh (Scene Attributes):**
  - `weather`: `clear`, `rainy`, `snowy`, `foggy`, `overcast`, `partly cloudy`
  - `timeofday`: `daytime`, `night`, `dawn/dusk`
  - `scene`: `city street`, `highway`, `residential`, `parking lot`, `tunnel`, `gas station`
- **Thuộc tính trên từng Bounding Box (Box Attributes):**
  - `occluded` (`true`/`false`): Vật thể có bị che khuất một phần bởi vật khác không?
  - `truncated` (`true`/`false`): Vật thể có bị cắt mất một phần ở mép khung hình camera không?

### 4.2. Lấy dữ liệu ở đâu nhanh, chuẩn và đỡ cực nhất?
Bạn **không cần** đăng ký chờ duyệt lâu hay tải file hàng chục GB dễ đứt mạng. Cách lấy như sau:
1. **Nguồn trên Kaggle (Khuyên dùng số 1 — Nhanh nhất):**
   - Mở Kaggle Notebook, bấm `Add Input` → tìm từ khóa **`solesensei_bdd100k`** (Dataset ID: `solesensei/solesensei_bdd100k`).
   - Bộ này có sẵn trọn vẹn ảnh `100k` (train/val/test) và file nhãn gốc `bdd100k_labels_images_train.json`, `bdd100k_labels_images_val.json`.
   - Ngay trên Kaggle Notebook đó, chúng ta viết 1 script Python lọc lấy đúng **2.000 ảnh đa dạng nhất từ tập `val`** (đủ ngày, đêm, mưa, cao tốc, phố đông), nén thành 1 file `bdd100k_m13_subset_2k.zip` (~380 MB) rồi tải thẳng về thư mục `/Users/macintoshhd/Documents/Build_phase/data/` trên máy Mac của bạn!
2. **Nguồn dự phòng chính thức:** Cổng dữ liệu Đại học UC Berkeley (`http://bdd-data.berkeley.edu/`) hoặc HuggingFace Datasets (`dgural/bdd100k`).

### 4.3. Chia 3 tập dữ liệu chuẩn mực cho dự án
Để không bị hiện tượng "học vẹt / rò rỉ dữ liệu" (Data Leakage) và đảm bảo máy chạy nhẹ:
1. **`Tập A — Ref-Train (10.000 – 20.000 ảnh, nằm yên trên Kaggle)`:** Dùng để fine-tune nhẹ mô hình Detector tham chiếu (`YOLOv11m` hoặc `RT-DETR-l`) cho quen thuộc hoàn toàn với 10 class chuẩn của BDD100K.
2. **`Tập B — Benchmark-2000 (2.000 ảnh từ tập Val, tải về máy Mac ~380 MB)`:** Dùng để huấn luyện chéo (5-Fold Cross Validation) cho bộ xếp hạng `LightGBM Ranker` và chạy thực nghiệm đo chính xác chỉ số **`Recall lỗi trong Top 20%`** trên quy mô lớn.
3. **`Tập C — CVAT-Pilot-200 (200 ảnh chọn lọc đẩy lên app.cvat.ai ~40 MB)`:** Chia thành 2 Jobs trên CVAT (Job 1: Duyệt kiểu cũ 100%; Job 2: Duyệt với sự trợ giúp của SpotlightQC) để bấm đồng hồ đo thực tế chỉ số **`Review Time Saved`**.

### 4.4. Giải quyết câu hỏi khó: "Lấy nhãn bị lỗi ở đâu ra để chấm điểm và kiểm chứng?"
Trong thực tế, bộ BDD100K gốc đã được kiểm duyệt khá kỹ. Để có dữ liệu mang lỗi sát thực tế nhất phục vụ huấn luyện bộ Ranker và đo Recall lỗi, chúng ta kết hợp **2 nguồn lỗi cực kỳ thuyết phục**:
1. **Nguồn 1 — Bộ Giả lập Lỗi Hành vi Người gán (Realistic Human Error Simulator) trên `Benchmark-2000`:**
   - Thay vì chèn lỗi ngẫu nhiên vô lý, ta lập trình chèn lỗi vào **~25% số ảnh (500/2.000 ảnh có lỗi, 1.500 ảnh sạch)** tuân theo **đúng xác suất mắc lỗi thật của con người**:
     - *Lỗi Sót vật thể (`Missing` - chiếm 40% lỗi):* Ưu tiên xóa xác suất cao ở các box có diện tích `< 32 × 32 px`, nằm ở vùng tối hoặc bị che khuất (`occluded=true`).
     - *Lỗi Nhầm Class (`Wrong Class` - chiếm 25% lỗi):* Chỉ tráo đổi giữa các cặp dễ nhầm thật sự (`pedestrian` ↔ `rider`, `car` ↔ `truck`, `truck` ↔ `bus`, `motorcycle` ↔ `bicycle`).
     - *Lỗi Vẽ ẩu lệch biên (`Poor Localization` - chiếm 15% lỗi):* Co kéo các cạnh box sao cho `IoU` với nhãn chuẩn tụt xuống vùng lửng lơ `0.45 – 0.65` (vẽ quá rộng hoặc cắt cụt vật thể).
     - *Lỗi Sai thuộc tính (`Wrong Attribute` - chiếm 10% lỗi):* Tắt cờ `occluded=false` ở những xe đang bị xe khác che lấp một nửa, hoặc quên bật `truncated=true` ở xe nằm sát rìa ảnh.
     - *Lỗi Vẽ đúp / Bóng ma (`Duplicate / Ghost Box` - chiếm 10% lỗi):* Nhân bản box lệch nhẹ hoặc đặt box nhầm lên vùng nhiễu/bóng kính.
   - **Lợi ích vàng:** Vì ta nắm trong tay bản gốc (Ground Truth sạch) trước khi chèn lỗi, ta biết **chính xác 100% ảnh nào có lỗi, lỗi gì, ở box nào** để tính ra con số `Recall@20%` không thể chối cãi!
2. **Nguồn 2 — Lỗi tự nhiên 100% trên `CVAT-Pilot-200`:**
   - Dùng một mô hình yếu (ví dụ YOLOv8n ngưỡng thấp) tạo nhãn nháp trên CVAT hoặc nhờ thành viên gán nhanh dưới áp lực thời gian → sinh ra các lỗi tự nhiên để chạy Pilot bấm giờ thực chiến! (Ngoài ra, công cụ của ta thậm chí còn có thể phát hiện ra một số lỗi nhãn gốc có thật ngay trong chính bộ BDD100K của Berkeley — đưa 3–5 tấm ảnh "bắt lỗi được cả bộ dữ liệu gốc quốc tế" vào slide thuyết trình thì hội đồng sẽ cực kỳ ấn tượng!).

---

## 5. Thiết kế Kỹ thuật Chuyên sâu: "Bộ não" Chấm điểm & Giải thích Lý do

### 5.1. Luồng hoạt động từ đầu đến cuối

```mermaid
sequenceDiagram
    autonumber
    participant CVAT as CVAT Project / Batch Nhãn
    participant FEAT as Bộ Trích xuất 4 Luồng Tín hiệu
    participant RANK as Meta-Ranker (LightGBM + SHAP)
    participant UI as Giao diện SpotlightQC
    participant REV as Reviewer (Người kiểm duyệt)

    CVAT->>FEAT: Xuất danh sách ảnh + Bounding Boxes + Thuộc tính người gán
    FEAT->>FEAT: (1) Đối chiếu Model + SAHI (Sót nhãn, Sai class, Lệch biên)
    FEAT->>FEAT: (2) Quét Luật Hình học & Phối cảnh (Sai cờ Occluded, Trùng box)
    FEAT->>FEAT: (3) Đo Độ khó ảnh (Độ tối, lóa sáng, mật độ xe)
    FEAT->>FEAT: (4) Nhân Trọng số An toàn ADAS & Bất thường tốc độ gán
    FEAT->>RANK: Ma trận đặc trưng cấp Box & cấp Ảnh
    RANK->>UI: Xếp hạng Risk Score (0-100) + Lý do Tiếng Việt + Tọa độ vùng lỗi
    UI->>REV: Hiển thị Top 20% ảnh nguy cơ cao nhất kèm Spotlight khoanh vùng
    REV->>CVAT: Click Deep-Link mở thẳng Frame lỗi trên CVAT để sửa ngay
    REV-->>UI: Đánh dấu "Đã sửa" hoặc "Báo giả" (Tự động tinh chỉnh hàng đợi)
```

### 5.2. Chi tiết 4 Luồng Tín hiệu Đặc trưng (4-Signal Architecture)

Với mỗi bức ảnh $I$, ta đối chiếu tập nhãn do người gán $B^H = \{b^H_1, \dots, b^H_n\}$ với tập dự đoán từ mô hình tham chiếu $B^M = \{b^M_1, \dots, b^M_m\}$ (bằng thuật toán ghép cặp tối ưu **Hungarian Matching** theo $\text{IoU}$):

#### Luồng 1: Tín hiệu Bất đồng Mô hình có Hiệu chuẩn & SAHI (Model-Disagreement Signals)
1. **Điểm nghi Sót vật thể (`Missing Object Risk`):**
   - Tìm mọi dự đoán của model/SAHI $b^M_j$ không khớp với bất kỳ box nào của người gán ($\max_i \text{IoU}(b^H_i, b^M_j) < 0.3$).
   - **Chống báo giả:** Thay vì dùng một ngưỡng cố định `conf > 0.5` cho mọi class, ta chuẩn hóa điểm tự tin theo ngưỡng trung bình của riêng từng class và điều kiện sáng (`daytime` vs `night`): $\tilde{p}_j = \max(0, p_j - \tau_{\text{class, time}})$.
2. **Điểm nghi Nhầm Class (`Class Confusion Risk` — Ứng dụng tư tưởng Cleanlab):**
   - Với cặp $(b^H_i, b^M_j)$ khớp vị trí ($\text{IoU} \ge 0.5$) nhưng khác nhãn ($c^H_i \neq c^M_j$), tính độ chênh xác suất giữa class model tin nhất và xác suất model gán cho class của con người: $\Delta p = p_M(c^M_j) - p_M(c^H_i)$. Điểm càng cao nếu $(c^H_i, c^M_j)$ nằm trong danh sách các cặp hay nhầm (`pedestrian`/`rider`, `car`/`truck`...).
3. **Điểm nghi Lệch biên Box (`Boundary Localization Risk`):**
   - Với cặp cùng class nhưng $\text{IoU}(b^H_i, b^M_j) \in [0.35, 0.68]$ (khớp lửng lơ — dấu hiệu vẽ quá rộng hoặc cắt hẹp ẩu), độ rủi ro tỉ lệ với $(0.75 - \text{IoU})$.
4. **Điểm nghi Vẽ dư / Bóng ma (`Ghost Box Risk`):**
   - Box của người gán $b^H_i$ mà ngay cả khi hạ ngưỡng model xuống cực thấp (`conf = 0.05`) vẫn hoàn toàn trống rỗng không có dự đoán nào giao cắt, đồng thời độ biến thiên điểm ảnh (edge gradient) bên trong box rất phẳng.

#### Luồng 2: Tín hiệu Luật Hình học, Phối cảnh & Thuộc tính (Zero-AI Geometric & Logic Rules)
Luồng này cực kỳ lợi hại vì **trời tối mù hay mưa bão model mù tịt thì luật hình học vẫn đúng 100%**:
1. **Bắt lỗi quên bật cờ `occluded`:**
   - Trong ảnh góc nhìn xe hơi, vật thể có cạnh đáy $y_{\max}$ nằm thấp hơn trên ảnh thường đứng **gần camera hơn** (che khuất vật đứng sau). Nếu Box $A$ (xa hơn) bị Box $B$ (gần hơn) đè lên với tỉ lệ diện tích $\frac{\text{Area}(A \cap B)}{\text{Area}(A)} > 0.30$, nhưng người gán lại để `A.occluded == False` $\rightarrow$ **Báo động đỏ sai thuộc tính!**
2. **Bắt lỗi quên bật cờ `truncated`:**
   - Box chạm sát 1 trong 4 mép khung hình ($\le 3$ pixel) và kích thước bị cụt bất thường so với tỉ lệ chuẩn của class nhưng `truncated == False`.
3. **Bắt lỗi Vẽ đúp (`Duplicate Box`):**
   - Hai box của người gán có $\text{IoU}(b^H_1, b^H_2) > 0.70$ cùng nhóm phương tiện.
4. **Bất thường Phối cảnh Xa–Gần (`Perspective Scale Outlier`):**
   - Thống kê từ tập chuẩn BDD100K mối quan hệ giữa tung độ đáy box $y_{\max}$ và chiều cao box $h$ cho từng class (ví dụ một chiếc `car` nằm sát chân trời $y \approx 360$ không thể cao 400px, hoặc một `pedestrian` cao ngang rộng như chiếc xe buýt). Tính điểm lệch chuẩn $|z\text{-score}| > 3.0$.

#### Luồng 3: Tín hiệu Độ khó Quang học & Bối cảnh (Scene Complexity Multiplier)
Trích xuất siêu nhanh bằng OpenCV trên từng ảnh:
- Độ sáng trung bình kênh Y/V (phát hiện ảnh quá tối `low-light` ban đêm).
- Tỉ lệ vùng cháy sáng bão hòa `pixel > 245` (phát hiện chói đèn pha ngược chiều `glare` / bóng nước mặt đường mưa).
- Độ nét Laplacian variance (phát hiện rung nhòe `motion blur`).
- Mật độ chen chúc (tổng số vật thể & tỉ lệ vật thể chồng lấn nhau) + Tỉ lệ vật thể siêu nhỏ ($< 32 \times 32$ px).

#### Luồng 4: Trọng số Mức độ Nguy hiểm Xe tự lái & Hành vi gán (Safety & Telemetry)
- **Hệ số An toàn ADAS ($W_{\text{safety}}$):**
  - Nhóm người tham gia giao thông dễ tổn thương (`pedestrian`, `rider`, `bicycle`, `motorcycle`) nằm ở nửa dưới khung hình (gần mũi xe): $W_{\text{safety}} = 2.0$.
  - Đèn tín hiệu & Biển báo (`traffic light`, `traffic sign`): $W_{\text{safety}} = 1.5$.
  - Phương tiện cơ giới thông thường ở xa: $W_{\text{safety}} = 1.0$.
- **Bất thường Tốc độ gán trên CVAT (Nếu đọc từ CVAT Job Logs):**
  - Tính chỉ số `Giây / Vật thể`. Nếu trung bình cả batch mất `6 giây/box`, nhưng ở Frame #310 có 20 vật thể mà người gán chỉ dừng lại 12 giây (`0.6 giây/box`) $\rightarrow$ tăng vọt điểm nghi ngờ làm ẩu!

### 5.3. Tổng hợp Điểm Rủi ro (`Meta-Ranker`) & Sinh Lý do Tiếng Việt Tường minh
1. **Cách tính điểm ban đầu (Giai đoạn MVP - Minh bạch dễ kiểm soát):**  
   Dùng công thức tổ hợp có trọng số rõ ràng để chạy ngay từ tuần đầu.
2. **Cách tính điểm nâng cao (Giai đoạn Hoàn thiện - Đúng chuẩn "Mức độ Nâng cao"):**  
   Huấn luyện mô hình **`LightGBM Classifier / Ranker`** trên ~25 đặc trưng tổng hợp từ 4 luồng trên để dự đoán xác suất $P(\text{Ảnh chứa lỗi nghiêm trọng}) \times 100$.
3. **Bộ thông dịch sang Lý do Tiếng Việt (`Explainability Engine`):**  
   Kết hợp giá trị đóng góp **SHAP** của LightGBM với danh sách các Box vi phạm cụ thể để sinh ra mảng `reasons` có cấu trúc JSON rõ ràng cho từng ảnh:
   ```json
   {
     "image_id": "b1c66a42-6f7d68ca.jpg",
     "cvat_frame": 142,
     "risk_score": 91.4,
     "priority_tier": "CRITICAL",
     "estimated_review_sec": 18,
     "reasons": [
       {
         "type": "MISSING_OBJECT",
         "severity": "HIGH",
         "bbox_hint": [942, 410, 995, 538],
         "message": "Nghi bỏ sót 1 'pedestrian' ở vùng tối bên phải (Độ tin cậy SAHI: 86%, Yếu tố an toàn cao)"
       },
       {
         "type": "ATTRIBUTE_CONFLICT",
         "severity": "MEDIUM",
         "annotation_id": 7,
         "bbox_hint": [412, 380, 620, 510],
         "message": "Box #7 (car) bị che khuất 44% bởi Box #3 nhưng đang để cờ occluded = False"
       }
     ]
   }
   ```

---

## 6. Hình dung Sản phẩm Đầu ra (Giao diện Web & Tích hợp CVAT)

Chúng ta sẽ xây dựng Web App bằng **`Streamlit`** (hoặc `FastAPI + React` nếu nhóm có bạn rành Frontend, nhưng **Streamlit** cực kỳ đẹp, vẽ biểu đồ và ảnh chồng lớp siêu nhanh bằng 100% Python, rất nhẹ cho máy 8GB RAM).

Giao diện gồm **2 Màn hình chính**:

### Màn hình 1: Bàn làm việc của Reviewer (Triage & Spotlight Workspace)
- **Cột Trái (25% màn hình) — Ranked Review Queue:**
  - Danh sách các Frame đã sắp xếp giảm dần theo `Risk Score` (từ 🔴 95 điểm xuống 🟢 5 điểm).
  - Bộ lọc nhanh: *Chỉ xem Top 20%*, *Chỉ xem lỗi Sót người đi bộ*, *Lọc theo cảnh Ban đêm/Mưa*.
- **Cột Giữa (50% màn hình) — Chế độ Soi đèn (Spotlight Canvas):**
  - Hiển thị bức ảnh giao thông cùng các box người gán (nét liền) và **vùng nghi lỗi nhấp nháy nổi bật / viền đứt nét màu đỏ vàng** ngay tại tọa độ nghi ngờ. Có nút bật/tắt lớp phủ để soi rõ điểm ảnh gốc bên dưới.
- **Cột Phải (25% màn hình) — Thẻ Giải thích Lý do & Hành động 1-Click:**
  - Liệt kê từng lý do bằng Tiếng Việt dễ đọc kèm phần trăm đóng góp vào điểm rủi ro.
  - Nút to nổi bật: **`🚀 Mở thẳng Frame #142 trên CVAT`** (bấm vào mở đúng tab trình duyệt CVAT ngay tại frame đó để sửa).
  - 3 nút phản hồi nhanh: `✅ Đã xác nhận & sửa lỗi` | `⚠️ Báo giả (Bỏ qua kiểu này)` | `⏭️ Ảnh ổn, qua nhanh`.

### Màn hình 2: Bảng điều khiển của Nhóm trưởng QC (QC Lead & Smart Stopping Dashboard)
- **Thanh trượt Ngân sách Review (Review Budget Slider):** Kéo chọn phần trăm muốn duyệt (ví dụ `20% = 400 ảnh`, ước tính tốn `~35 phút`), hệ thống báo ngay ước tính bắt được **`~83% tổng lỗi`** của toàn batch.
- **Đèn báo Điểm dừng An toàn (Smart Stopping Indicator):** Theo dõi tỉ lệ bắt trúng lỗi thực tế của 25 ảnh vừa duyệt gần nhất. Khi tỉ lệ trúng tụt xuống $< 4\%$, hệ thống thông báo có thể dừng review sớm và duyệt phần còn lại để tiết kiệm nhân lực.
- **Thống kê Lỗi theo Loại & Cảnh:** Giúp QC Lead biết hôm nay đội Annotator hay sai lỗi gì nhất để nhắc nhở ngay đầu ca sau.

---

## 7. Phương pháp Đo lường Chỉ số Bắt buộc (Baseline → Pilot)

Đề bài M13 chấm điểm trực tiếp dựa trên 2 chỉ số sau. Chúng ta cần thiết lập công thức và kịch bản đo chuẩn xác ngay từ đầu:

### 7.1. Chỉ số 1: `Recall lỗi trong Top 20%` (`Error Recall@20%`)

$$\text{Error Recall@20\%} = \frac{N_{\text{errors in Top 20\%}}}{N_{\text{total errors in Batch}}} \times 100\%$$

*(Trong đó: tử số là số ảnh thực sự có lỗi nằm trong Top 20% đầu hàng đợi ưu tiên; mẫu số là tổng số ảnh thực sự có lỗi trong toàn bộ Batch. Chúng ta đo thêm chỉ số phụ ăn điểm: **`Bug-Level Recall@20%`** — tỉ lệ tổng số box lỗi bắt được, và **`Safety-Critical Recall@20%`** — tỉ lệ bắt được lỗi liên quan đến người đi bộ/xe hai bánh trong Top 20%).*

**Bảng kịch bản đối chứng trên tập `Benchmark-2000` (Kỳ vọng thực tế):**
| Phương pháp xếp hạng | Mô tả | Recall lỗi trong Top 20% (Kỳ vọng) | Đánh giá |
| :--- | :--- | :---: | :--- |
| **Baseline 1: Random 20%** | Bốc ngẫu nhiên 20% ảnh kiểm tra (Cách đội QC hay làm khi vội). | `~20%` | Bỏ lọt 80% lỗi. |
| **Baseline 2: Heuristic Đếm số Box** | Ưu tiên ảnh có nhiều box nhất lên trước. | `~40% – 45%` | Bỏ sót hoàn toàn ảnh vắng xe nhưng thiếu nhãn hoặc sai thuộc tính. |
| **Baseline 3: Đơn luồng 1 Model YOLO** | Chỉ xếp theo số box lệch với 1 model YOLOv8 cơ bản. | `~55% – 63%` | Dính nhiều báo giả ở ảnh tối/mưa chiếm mất chỗ trong Top 20%. |
| **🚀 Pilot: SpotlightQC (Đề xuất)** | **4 luồng tín hiệu + SAHI + Luật Hình học + LightGBM Ranker.** | **`78% – 86%+`** *(>90% với lỗi Safety)* | **Tăng gấp ~4 lần hiệu quả so với kiểm tra ngẫu nhiên!** |

### 7.2. Chỉ số 2: `Review Time Saved` (Thời gian kiểm duyệt tiết kiệm được)
Thực hiện thí nghiệm đối chứng trên **2 Batch tương đương (mỗi Batch 100 ảnh BDD100K trên CVAT, chứa ~25 ảnh có lỗi cài sẵn + tự nhiên)**:
- **Ca đối chứng (Baseline — Review 100% tuần tự trên CVAT không có SpotlightQC):**
  - Đo tổng thời gian từ Frame 0 → Frame 99 ($T_{\text{baseline}}$, thường mất khoảng **45 – 60 phút** cho 100 ảnh giao thông phức tạp) và tổng số lỗi tìm ra.
- **Ca thử nghiệm (Pilot — Dùng SpotlightQC duyệt Top 20%–25% có khoanh vùng sẵn):**
  - Reviewer chỉ mở các ảnh được SpotlightQC đẩy lên đầu và nhìn thẳng vào vùng khoanh sáng để sửa trên CVAT.
  - Đo tổng thời gian thực hiện ($T_{\text{pilot}}$, kỳ vọng chỉ mất **12 – 16 phút**) mà vẫn bắt được `> 80%` tổng số lỗi!
  - Công thức:

$$\text{Review Time Saved (\%)} = \frac{T_{\text{baseline}} - T_{\text{pilot}}}{T_{\text{baseline}}} \times 100\% \approx \mathbf{65\% - 75\%}$$

---

## 8. Tech Stack & Cấu trúc Thư mục Dự án

### 8.1. Bộ công cụ kỹ thuật (100% Mã nguồn mở, Miễn phí, Nhẹ máy)
- **Ngôn ngữ:** `Python 3.11` (Đã có sẵn trên máy bạn).
- **Xử lý dữ liệu & Hình học:** `NumPy`, `Pandas`, `PyArrow` (đọc/ghi `.parquet` siêu nhẹ), `Shapely` / `OpenCV-headless` (tính IoU, che khuất, độ sáng/nhòe ảnh).
- **AI & Tầm nhìn máy tính (Chạy trên Kaggle GPU):** `Ultralytics` (`YOLOv11m` / `RT-DETR`), `SAHI` (cắt lát bắt vật thể nhỏ), `ONNXRuntime` / `OpenVINO` (nếu chạy lẻ trên Mac).
- **Xếp hạng Rủi ro & Giải thích (Chạy trên Mac):** `cleanlab` (Confident Learning phát hiện nhãn nhiễu), `LightGBM`, `scikit-learn`, `shap`.
- **Tích hợp CVAT:** `cvat-sdk` (thư viện Python chính thức của CVAT).
- **Web App & Trực quan hóa:** `Streamlit`, `Plotly` (vẽ đường cong bắt lỗi tương tác), `Pillow` (vẽ lớp phủ Spotlight).

### 8.2. Cấu trúc thư mục chuẩn bị dựng tại `/Users/macintoshhd/Documents/Build_phase`

```text
Build_phase/
├── M13_SpotlightQC_Master_Plan.md     # Tài liệu định hướng & kế hoạch tổng thể (File này)
├── requirements.txt                   # Các thư viện nhẹ cài trên máy Mac (< 500MB)
├── configs/
│   └── config.yaml                    # Cấu hình ngưỡng class, trọng số an toàn ADAS, link CVAT
├── notebooks_cloud/                   # Các Notebook đem lên Kaggle GPU T4 chạy
│   ├── 01_prepare_bdd100k_subset.ipynb    # Lọc 2.000 ảnh đa dạng + nén tải về Mac
│   └── 02_run_detector_and_sahi.ipynb     # Fine-tune nhẹ / chạy Detector + SAHI xuất .parquet
├── data/                              # Dữ liệu tinh gọn lưu trên Mac (~450MB)
│   ├── images_subset_2k/              # Ảnh BDD100K phục vụ Benchmark & Demo
│   ├── annotations_clean.json         # Nhãn gốc chuẩn để đối chiếu chấm điểm
│   ├── annotations_noisy_eval.json    # Nhãn có lỗi giả lập hành vi người dùng
│   └── model_predictions.parquet      # Kết quả dự đoán từ Kaggle tải về (~15MB)
├── src/                               # Mã nguồn cốt lõi chạy mượt trên máy Mac
│   ├── error_simulator.py             # Bộ tạo lỗi thực tế (Missing, Wrong class, Loose, Occluded)
│   ├── signals/
│   │   ├── model_disagreement.py      # Luồng 1: Hungarian matching, Cleanlab margin, SAHI
│   │   ├── geometry_rules.py          # Luồng 2: Luật che khuất occluded, trùng box, phối cảnh
│   │   ├── image_difficulty.py        # Luồng 3: Độ tối, lóa đèn, độ nhòe, mật độ
│   │   └── safety_telemetry.py        # Luồng 4: Trọng số an toàn ADAS & tốc độ gán CVAT
│   ├── ranker/
│   │   ├── meta_ranker.py             # Huấn luyện LightGBM & xuất điểm Risk Score 0-100
│   │   └── reason_generator.py        # Dịch điểm đặc trưng + SHAP thành lời giải thích Tiếng Việt
│   ├── cvat_bridge/
│   │   └── client.py                  # Kết nối app.cvat.ai kéo nhãn & tạo Deep-Link tới từng Frame
│   └── evaluation/
│       └── metrics.py                 # Tính Recall@10%, Recall@20%, Lift Curve, Time Saved
└── app/
    └── streamlit_app.py               # Giao diện Web SpotlightQC (Hàng đợi + Soi vùng lỗi + Dashboard)
```

---

## 9. Lộ trình Triển khai Từng Bước (Step-by-Step Execution Plan)

Lộ trình được chia làm **5 Giai đoạn (Phases)** rõ ràng. Bạn có thể làm tuần tự (nếu làm 1–2 người) hoặc chia song song (nếu nhóm 3–4 người). Ở cuối mỗi giai đoạn đều có **sản phẩm chạy được ngay** để báo cáo tiến độ cho Mentor!

### 🔹 Giai đoạn 1: Dựng Môi trường, Lấy Dữ liệu Tinh gọn & Bộ Giả lập Lỗi (1 – 2 ngày)
- **Chạy ở đâu:** Kaggle (30 phút) + Máy Mac của bạn.
- **Các việc cụ thể:**
  1. Tạo môi trường ảo Python `venv` sạch sẽ trên máy Mac (`python3 -m venv .venv`).
  2. Lên Kaggle mở dataset `solesensei_bdd100k`, viết script chọn lọc có phân tầng (Stratified Sampling) lấy đúng **2.000 ảnh** từ tập `val` (đảm bảo đủ ban ngày, ban đêm, trời mưa, đường phố đông, cao tốc) + xuất kèm file JSON nhãn chuẩn. Tải gói `.zip` (~380 MB) về máy Mac.
  3. Viết `error_simulator.py` trên máy Mac để sinh tập kiểm thử có nhãn lỗi thực tế (lưu vết rõ `ground_truth_errors.json` ghi nhận ảnh nào bị chèn lỗi gì, ở box nào) + viết hàm chấm điểm `Recall@20%` và các Baseline đơn giản (Random 20%, Đếm số box).
- **Đầu ra kiểm chứng:** Đã có dữ liệu thật trên máy và chạy ra được con số Baseline đầu tiên (`Random Recall@20% ≈ 20%`, `Box-Count Recall@20% ≈ 42%`).

### 🔹 Giai đoạn 2: Chạy AI Detector + SAHI trên Cloud GPU (2 ngày)
- **Chạy ở đâu:** Kaggle Notebook bật **GPU T4 x2** (Miễn phí).
- **Các việc cụ thể:**
  1. Lấy mô hình `YOLOv11m` hoặc `RT-DETR-l`, fine-tune trên 10.000 – 15.000 ảnh thuộc tập `train` của BDD100K (hoặc dùng trọng số pretrained BDD100K) để mô hình nhận diện chuẩn toàn bộ 10 class giao thông.
  2. Chạy suy luận kết hợp **2 chế độ** lên 2.000 ảnh tập Benchmark (và 200 ảnh tập Pilot):
     - *Chế độ toàn ảnh (Full-frame)* với ngưỡng thấp `conf = 0.10` kèm đầy đủ vector xác suất 10 class (phục vụ tính độ nhầm lẫn class của Cleanlab).
     - *Chế độ cắt lát **SAHI** (khung trượt 640×640)* để gom trọn vẹn các đèn giao thông, biển báo và người đi bộ nhỏ ở xa.
  3. Đóng gói toàn bộ kết quả dự đoán thành file `model_predictions.parquet` (~15 MB) tải về thư mục `data/` trên máy Mac. *(Tiện tay xuất thêm 1 bản model định dạng OpenVINO ~40MB tải về Mac dự phòng).*
- **Đầu ra kiểm chứng:** File `.parquet` nằm gọn trên máy Mac — từ giây phút này trở đi, **mọi bước thử nghiệm thuật toán trên Mac chỉ mất vài giây mà không cần đụng tới GPU nữa!**

### 🔹 Giai đoạn 3: Xây dựng "Bộ não" 4 Luồng Tín hiệu + Xếp hạng + Giải thích Lý do (3 – 4 ngày)
- **Chạy ở đâu:** 100% trên máy Mac của bạn (Cực nhẹ).
- **Các việc cụ thể:**
  1. Lập trình `geometry_rules.py` (kiểm tra mâu thuẫn che khuất `occluded`, `truncated`, box đè nhau, kích thước bất thường theo trục dọc $y$) và `image_difficulty.py` (độ tối, lóa, nhòe).
  2. Lập trình `model_disagreement.py` ghép cặp Hungarian giữa nhãn cần kiểm tra và dự đoán trong file `.parquet`, tính điểm nghi Sót nhãn, Nhầm class, Lệch biên, Dư box + nhân trọng số an toàn ADAS.
  3. Huấn luyện chéo (5-Fold Cross-Validation) mô hình **`LightGBM`** để gộp toàn bộ các tín hiệu thành `Risk Score (0–100)`.
  4. Lập trình `reason_generator.py` kết hợp giá trị đóng góp SHAP và tọa độ box lỗi để xuất ra câu giải thích Tiếng Việt cụ thể.
  5. Chạy đánh giá so sánh đầy đủ 4 phương pháp (Random vs Box-Count vs Single-YOLO vs **SpotlightQC**), vẽ biểu đồ đường cong bắt lỗi!
- **Đầu ra kiểm chứng:** Bảng kết quả thực nghiệm sắc nét chứng minh **Recall lỗi trong Top 20% vọt từ ~20% (Random) / ~58% (YOLO thường) lên ~80%–85%+ (SpotlightQC)**!

### 🔹 Giai đoạn 4: Xây dựng Web App SpotlightQC & Nối trực tiếp với CVAT Cloud (2 – 3 ngày)
- **Chạy ở đâu:** Máy Mac của bạn + Tài khoản miễn phí trên `https://app.cvat.ai`.
- **Các việc cụ thể:**
  1. Tạo tài khoản trên `app.cvat.ai`, tạo Project gồm đúng 10 class và 2 thuộc tính (`occluded`, `truncated`) của BDD100K, đẩy 200 ảnh tập Pilot lên thành 2 Jobs (100 ảnh/Job).
  2. Viết `cvat_bridge/client.py` dùng `cvat-sdk` kéo tự động nhãn từ Job trên CVAT về máy Mac, chấm điểm rủi ro và sinh link nhảy thẳng tới từng frame (`https://app.cvat.ai/tasks/{task_id}/jobs/{job_id}?frame={frame_idx}`).
  3. Xây dựng giao diện Web `streamlit_app.py`: Hàng đợi ưu tiên + Ảnh vẽ vòng sáng Spotlight tại vùng nghi lỗi + Thẻ lý do Tiếng Việt + Nút nhảy sang CVAT + Thanh trượt Điểm dừng thông minh + Nút lọc bỏ báo giả.
- **Đầu ra kiểm chứng:** Demo bấm từ Web App nhảy thẳng vào đúng Frame lỗi trên CVAT mượt mà trong 1 giây!

### 🔹 Giai đoạn 5: Chạy Pilot Bấm giờ Thực tế & Đóng gói Báo cáo / Slide Bảo vệ (1 – 2 ngày)
- **Chạy ở đâu:** Trên Web App SpotlightQC + CVAT.
- **Các việc cụ thể:**
  1. Bấm đồng hồ thực hiện Pilot review trên 2 Jobs CVAT (Job A duyệt tuần tự 100%, Job B duyệt Top 20–25% qua SpotlightQC). Ghi lại video màn hình thao tác + bảng số liệu thời gian tiết kiệm thực tế (`Review Time Saved`).
  2. Săn thêm 3–5 bức ảnh mà SpotlightQC phát hiện ra **nhãn gốc của chính bộ BDD100K bị gán thiếu/sai** để đưa vào phần điểm nhấn báo cáo.
  3. Hoàn thiện README, báo cáo tổng kết và Slide thuyết trình.

---

## 10. Quản trị Rủi ro & Phương án Dự phòng (Plan B)

| Rủi ro có thể gặp | Mức độ | Phương án xử lý gọn nhẹ (Plan B) |
| :--- | :---: | :--- |
| **Mạng hội trường lúc thuyết trình yếu, `app.cvat.ai` load chậm** | Trung bình | Tích hợp sẵn **Chế độ Offline Demo** ngay trên Web App + quay sẵn 1 clip GIF/MP4 30 giây cảnh bấm nhảy sang CVAT sửa lỗi phòng trường hợp rớt mạng. |
| **Model SAHI bắt nhầm bóng phản chiếu trên kính cửa hàng là người đi bộ** | Hay gặp | Đã có 2 lớp chắn: (1) Luật phối cảnh loại bỏ vật thể lơ lửng sai vị trí mặt đất, và (2) Nút **`Báo giả (Dismiss Pattern)`** trên giao diện giúp Reviewer dập cảnh báo tương tự ngay lập tức. |
| **Quá trình huấn luyện Detector trên Kaggle bị ngắt giữa chừng** | Thấp | Bật tham số `save_period=5` lưu checkpoint mỗi 5 epochs trên Kaggle, hoặc dùng kết hợp model `YOLOv11m` fine-tune nhanh (15 epochs trên 15.000 ảnh BDD100K với GPU T4x2 chỉ mất khoảng **35–45 phút**!). |
| **Máy 8GB RAM mở quá nhiều tab Chrome bị chậm lúc code** | Trung bình | Toàn bộ dữ liệu trung gian lưu dạng `.parquet` (đọc tốn < 50MB RAM), xử lý ảnh mở từng tấm khi hiển thị trên UI (Lazy Loading) thay vì nạp cả 2.000 bức ảnh vào RAM cùng lúc. |

---

## TÓM LẠI: BƯỚC TIẾP THEO CHÚNG TA SẼ LÀM GÌ?

Sau khi bạn đọc xong bản định hướng này, nếu bạn thấy hoàn toàn rõ ràng và đồng ý với kế hoạch, bạn chỉ cần nhắn mình:
1. **Số lượng thành viên trong nhóm bạn** và **thời hạn (bao nhiêu ngày/tuần)** cần hoàn thành đề tài này (để mình tinh chỉnh độ sâu vừa vặn nhất với quỹ thời gian).
2. Cho biết bạn đã có sẵn tài khoản **Kaggle** và **`app.cvat.ai`** chưa (hoặc bên chương trình có cấp sẵn server CVAT riêng không).

Ngay sau đó, mình sẽ bắt tay cùng bạn **dựng ngay khung dự án (Giai đoạn 1)** trực tiếp trong thư mục `Build_phase` này!
