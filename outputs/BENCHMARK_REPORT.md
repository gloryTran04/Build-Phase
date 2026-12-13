# BÁO CÁO KẾT QUẢ THỰC NGHIỆM MVP — ĐỀ TÀI M13 (SpotlightQC)

- **Tổng số ảnh kiểm thử (BDD100K schema):** `2000` frames
- **Số ảnh chứa lỗi thực tế:** `388` frames (19.4%)
- **Thời gian chạy toàn bộ pipeline trên MacBook Intel i5 (8GB RAM):** `101.48 giây`

## 1. Bảng Đối Chứng Chỉ Số M13 (Baseline → Pilot)

| Phương pháp | Recall lỗi @ Top 10% | **Recall lỗi @ Top 20%** | Safety Recall @ Top 20% | Precision @ Top 20% | **Review Time Saved (Top 20%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Random Spot-Check 20% | 8.8% | 18.8% | 23.0% | 18.2% | 79.7% |
| Baseline 2: Box-Count Heuristic | 12.1% | 21.6% | 25.7% | 21.0% | 69.7% |
| Baseline 3: Single-Model YOLO (Naive) | 12.4% | 23.7% | 25.7% | 23.0% | 71.8% |
| **Pilot: SpotlightQC (4-Signal + GBDT)** | 49.0% | **70.6%** | 74.3% | 68.5% | **88.1%** |
| **Pilot+: SpotlightQC (DA + Online Active Learning)** | 49.2% | **71.9%** | 77.0% | 69.8% | **88.2%** |

## 2. Điểm Nhấn Phân Tích
- **Vượt trội hoàn toàn so với Spot-check ngẫu nhiên:** Tại cùng ngân sách kiểm tra Top 20% hàng đợi, **SpotlightQC** bắt được **71.9%** tổng số ảnh lỗi (gấp **3.60 lần** so với Random `18.8%`).
- **Khắc phục triệt để bẫy báo giả của YOLO đơn thuần:** Phương pháp Naive Single-Model chỉ đạt `23.7%` do bị lóa đèn ban đêm/mưa đánh lừa và bỏ sót vật thể nhỏ/lỗi thuộc tính `occluded`. SpotlightQC vọt lên **71.9%** (và bắt tới **77.0%** lỗi nghiêm trọng về an toàn giao thông!).
- **Tiết kiệm thời gian kiểm duyệt (`Review Time Saved`):** Nhờ chỉ cần duyệt Top 20% kết hợp khoanh sáng đúng tọa độ lỗi (Spotlight Overlay), thời gian QC toàn batch giảm từ `1324.5 phút` xuống còn `156.6 phút` (**tiết kiệm 88.2% thời gian**).

## 3. Ví dụ Top 3 Ảnh Đầu Hàng Đợi Ưu Tiên (`outputs/ranked_review_queue.json`)

### Hạng #1: `c29d13ba-67447c50.jpg` (Frame #1401) — Risk Score: **98.89/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=1401
- `[BOUNDARY_MISMATCH | HIGH]` [CCCL] Box #187763 ('car') nghi vẽ rộng dư mép (loose) (IoU=0.42, ContainmentGap=0.48)
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #187769 trùng với Box #187758 ('car', IoU = 0.88)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 9.6s cho 12 vật thể (0.8s/box)

### Hạng #2: `c3367099-841c2fba.jpg` (Frame #1446) — Risk Score: **98.88/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=1446
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #195062 gán 'traffic sign' nhưng nghi nhầm với 'car' (Cleanlab margin=0.98, đồng thuận=100%)
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #195068 gán 'traffic sign' nhưng nghi nhầm với 'car' (Cleanlab margin=0.89, đồng thuận=100%)
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #195069 gán 'traffic sign' nhưng nghi nhầm với 'car' (Cleanlab margin=0.85, đồng thuận=100%)
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #195070 gán 'traffic sign' nhưng nghi nhầm với 'car' (Cleanlab margin=0.88, đồng thuận=100%)
- `[CLASS_CONFUSION | CRITICAL]` [CCCL] Box #195071 gán 'traffic sign' nhưng nghi nhầm với 'car' (Cleanlab margin=0.47, đồng thuận=100%)

### Hạng #3: `b54578dc-5120800c.jpg` (Frame #312) — Risk Score: **98.84/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=312
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #39058 trùng với Box #39044 ('car', IoU = 0.83)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 24.3s cho 18 vật thể (1.4s/box)
