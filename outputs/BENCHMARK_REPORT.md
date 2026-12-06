# BÁO CÁO KẾT QUẢ THỰC NGHIỆM MVP — ĐỀ TÀI M13 (SpotlightQC)

- **Tổng số ảnh kiểm thử (BDD100K schema):** `2000` frames
- **Số ảnh chứa lỗi thực tế:** `471` frames (23.5%)
- **Thời gian chạy toàn bộ pipeline trên MacBook Intel i5 (8GB RAM):** `12.62 giây`

## 1. Bảng Đối Chứng Chỉ Số M13 (Baseline → Pilot)

| Phương pháp | Recall lỗi @ Top 10% | **Recall lỗi @ Top 20%** | Safety Recall @ Top 20% | Precision @ Top 20% | **Review Time Saved (Top 20%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Random Spot-Check 20% | 10.6% | 20.8% | 27.5% | 24.5% | 80.3% |
| Baseline 2: Box-Count Heuristic | 13.4% | 22.5% | 22.1% | 26.5% | 69.7% |
| Baseline 3: Single-Model YOLO (Naive) | 13.4% | 26.5% | 29.8% | 31.2% | 71.8% |
| **Pilot: SpotlightQC (4-Signal + GBDT)** | 41.8% | **61.6%** | 62.6% | 72.5% | **88.0%** |

## 2. Điểm Nhấn Phân Tích
- **Vượt trội hoàn toàn so với Spot-check ngẫu nhiên:** Tại cùng ngân sách kiểm tra Top 20% hàng đợi, **SpotlightQC** bắt được **61.6%** tổng số ảnh lỗi (gấp **3.08 lần** so với Random `20.8%`).
- **Khắc phục triệt để bẫy báo giả của YOLO đơn thuần:** Phương pháp Naive Single-Model chỉ đạt `26.5%` do bị lóa đèn ban đêm/mưa đánh lừa và bỏ sót vật thể nhỏ/lỗi thuộc tính `occluded`. SpotlightQC vọt lên **61.6%** (và bắt tới **62.6%** lỗi nghiêm trọng về an toàn giao thông!).
- **Tiết kiệm thời gian kiểm duyệt (`Review Time Saved`):** Nhờ chỉ cần duyệt Top 20% kết hợp khoanh sáng đúng tọa độ lỗi (Spotlight Overlay), thời gian QC toàn batch giảm từ `1331.4 phút` xuống còn `160.4 phút` (**tiết kiệm 88.0% thời gian**).

## 3. Ví dụ Top 3 Ảnh Đầu Hàng Đợi Ưu Tiên (`outputs/ranked_review_queue.json`)

### Hạng #1: `b7007510-f6b3b182.jpg` (Frame #1347) — Risk Score: **99.47/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** https://app.cvat.ai/tasks/101/jobs/201?frame=1347
- `[MISSING_OBJECT | CRITICAL]` [CCCL] Nghi bỏ sót 'pedestrian' ở vùng bên trái (đồng thuận 100%, conf=0.60 vs t_c=0.64)
- `[MISSING_OBJECT | CRITICAL]` [CCCL] Nghi bỏ sót 'traffic sign' ở vùng bên trái (đồng thuận 100%, conf=0.69 vs t_c=0.67)
- `[MISSING_OBJECT | CRITICAL]` [CCCL] Nghi bỏ sót 'traffic sign' ở vùng bên trái (đồng thuận 100%, conf=0.62 vs t_c=0.67)
- `[BOUNDARY_MISMATCH | HIGH]` [CCCL] Box #58974 ('car') nghi cắt hẹp thiếu thân (tight) (IoU=0.35, ContainmentGap=0.42)
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #58978 trùng với Box #58970 ('car', IoU = 0.89)

### Hạng #2: `b4235ab3-b305d3e9.jpg` (Frame #1773) — Risk Score: **99.47/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** https://app.cvat.ai/tasks/101/jobs/201?frame=1773
- `[MISSING_OBJECT | CRITICAL]` [CCCL] Nghi bỏ sót 'traffic sign' ở vùng giữa đường (đồng thuận 100%, conf=0.80 vs t_c=0.67)
- `[BOUNDARY_MISMATCH | HIGH]` [CCCL] Box #25654 ('traffic sign') nghi cắt hẹp thiếu thân (tight) (IoU=0.30, ContainmentGap=0.70)
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #25665 trùng với Box #25658 ('car', IoU = 0.90)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 10.8s cho 12 vật thể (0.9s/box)

### Hạng #3: `b84dbc8e-94bbc315.jpg` (Frame #1391) — Risk Score: **99.4/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** https://app.cvat.ai/tasks/101/jobs/201?frame=1391
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #73817 trùng với Box #73812 ('traffic light', IoU = 0.87)
- `[GHOST_BOX | HIGH]` Box #73815 ('traffic sign') không khớp bất kỳ tín hiệu vật thể nào (Nghi vẽ dư / nhầm bóng phản chiếu)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 18.8s cho 14 vật thể (1.3s/box)
