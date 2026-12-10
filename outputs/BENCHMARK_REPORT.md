# BÁO CÁO KẾT QUẢ THỰC NGHIỆM MVP — ĐỀ TÀI M13 (SpotlightQC)

- **Tổng số ảnh kiểm thử (BDD100K schema):** `2000` frames
- **Số ảnh chứa lỗi thực tế:** `388` frames (19.4%)
- **Thời gian chạy toàn bộ pipeline trên MacBook Intel i5 (8GB RAM):** `90.96 giây`

## 1. Bảng Đối Chứng Chỉ Số M13 (Baseline → Pilot)

| Phương pháp | Recall lỗi @ Top 10% | **Recall lỗi @ Top 20%** | Safety Recall @ Top 20% | Precision @ Top 20% | **Review Time Saved (Top 20%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Random Spot-Check 20% | 8.8% | 18.8% | 23.0% | 18.2% | 79.7% |
| Baseline 2: Box-Count Heuristic | 12.1% | 21.6% | 25.7% | 21.0% | 69.7% |
| Baseline 3: Single-Model YOLO (Naive) | 12.4% | 23.7% | 25.7% | 23.0% | 71.8% |
| **Pilot: SpotlightQC (4-Signal + GBDT)** | 48.2% | **70.6%** | 74.3% | 68.5% | **88.0%** |
| **Pilot+: SpotlightQC (DA + Online Active Learning)** | 48.2% | **71.1%** | 75.7% | 69.0% | **88.1%** |

## 2. Điểm Nhấn Phân Tích
- **Vượt trội hoàn toàn so với Spot-check ngẫu nhiên:** Tại cùng ngân sách kiểm tra Top 20% hàng đợi, **SpotlightQC** bắt được **71.1%** tổng số ảnh lỗi (gấp **3.56 lần** so với Random `18.8%`).
- **Khắc phục triệt để bẫy báo giả của YOLO đơn thuần:** Phương pháp Naive Single-Model chỉ đạt `23.7%` do bị lóa đèn ban đêm/mưa đánh lừa và bỏ sót vật thể nhỏ/lỗi thuộc tính `occluded`. SpotlightQC vọt lên **71.1%** (và bắt tới **75.7%** lỗi nghiêm trọng về an toàn giao thông!).
- **Tiết kiệm thời gian kiểm duyệt (`Review Time Saved`):** Nhờ chỉ cần duyệt Top 20% kết hợp khoanh sáng đúng tọa độ lỗi (Spotlight Overlay), thời gian QC toàn batch giảm từ `1324.5 phút` xuống còn `157.2 phút` (**tiết kiệm 88.1% thời gian**).

## 3. Ví dụ Top 3 Ảnh Đầu Hàng Đợi Ưu Tiên (`outputs/ranked_review_queue.json`)

### Hạng #1: `b803d91d-10ed2f67.jpg` (Frame #533) — Risk Score: **98.96/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=533
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #71312 gán 'truck' nhưng nghi nhầm với 'car' (Cleanlab margin=0.98, đồng thuận=100%)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 12.2s cho 13 vật thể (0.9s/box)

### Hạng #2: `c4ab81ac-4bd1c081.jpg` (Frame #1546) — Risk Score: **98.9/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=1546
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #211499 gán 'truck' nhưng nghi nhầm với 'car' (Cleanlab margin=0.97, đồng thuận=100%)
- `[OCCLUSION_CONFLICT | MEDIUM]` Box #211495 ('car') bị che khuất 84% bởi Box #211503 nhưng đang để cờ occluded = False
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 20.8s cho 16 vật thể (1.3s/box)
- `[PERSPECTIVE_OUTLIER | MEDIUM]` Box #211495 ('car') bất thường hình học/phối cảnh: tỉ lệ rộng/cao lệch chuẩn batch (ar=3.33, |z|=4.3)

### Hạng #3: `ba479cb3-a99a833a.jpg` (Frame #689) — Risk Score: **98.84/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=689
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #93003 gán 'traffic sign' nhưng nghi nhầm với 'traffic light' (Cleanlab margin=0.59, đồng thuận=100%)
- `[BOUNDARY_MISMATCH | HIGH]` [CCCL] Box #92988 ('car') nghi cắt hẹp thiếu thân (tight) (IoU=0.37, ContainmentGap=0.48)
- `[OCCLUSION_CONFLICT | MEDIUM]` Box #92989 ('car') bị che khuất 53% bởi Box #92990 nhưng đang để cờ occluded = False
- `[GHOST_BOX | HIGH]` [CCCL] Box #93005 ('car') không khớp tín hiệu đồng thuận nào (Nghi hộp ma / bóng phản chiếu)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 29.1s cho 24 vật thể (1.2s/box)
