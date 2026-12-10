# BÁO CÁO KẾT QUẢ THỰC NGHIỆM MVP — ĐỀ TÀI M13 (SpotlightQC)

- **Tổng số ảnh kiểm thử (BDD100K schema):** `2000` frames
- **Số ảnh chứa lỗi thực tế:** `471` frames (23.5%)
- **Thời gian chạy toàn bộ pipeline trên MacBook Intel i5 (8GB RAM):** `67.47 giây`

## 1. Bảng Đối Chứng Chỉ Số M13 (Baseline → Pilot)

| Phương pháp | Recall lỗi @ Top 10% | **Recall lỗi @ Top 20%** | Safety Recall @ Top 20% | Precision @ Top 20% | **Review Time Saved (Top 20%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Random Spot-Check 20% | 10.6% | 20.8% | 27.5% | 24.5% | 80.3% |
| Baseline 2: Box-Count Heuristic | 13.4% | 22.5% | 22.1% | 26.5% | 69.7% |
| Baseline 3: Single-Model YOLO (Naive) | 13.4% | 26.5% | 29.8% | 31.2% | 71.8% |
| **Pilot: SpotlightQC (4-Signal + GBDT)** | 41.8% | **62.4%** | 61.8% | 73.5% | **87.8%** |

## 2. Điểm Nhấn Phân Tích
- **Vượt trội hoàn toàn so với Spot-check ngẫu nhiên:** Tại cùng ngân sách kiểm tra Top 20% hàng đợi, **SpotlightQC** bắt được **62.4%** tổng số ảnh lỗi (gấp **3.12 lần** so với Random `20.8%`).
- **Khắc phục triệt để bẫy báo giả của YOLO đơn thuần:** Phương pháp Naive Single-Model chỉ đạt `26.5%` do bị lóa đèn ban đêm/mưa đánh lừa và bỏ sót vật thể nhỏ/lỗi thuộc tính `occluded`. SpotlightQC vọt lên **62.4%** (và bắt tới **61.8%** lỗi nghiêm trọng về an toàn giao thông!).
- **Tiết kiệm thời gian kiểm duyệt (`Review Time Saved`):** Nhờ chỉ cần duyệt Top 20% kết hợp khoanh sáng đúng tọa độ lỗi (Spotlight Overlay), thời gian QC toàn batch giảm từ `1331.4 phút` xuống còn `162.2 phút` (**tiết kiệm 87.8% thời gian**).

## 3. Ví dụ Top 3 Ảnh Đầu Hàng Đợi Ưu Tiên (`outputs/ranked_review_queue.json`)

### Hạng #1: `b7007510-f6b3b182.jpg` (Frame #1347) — Risk Score: **98.33/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=1347
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #58978 trùng với Box #58970 ('car', IoU = 0.89)
- `[BOUNDARY_MISMATCH | HIGH]` Box #58974 ('car') nghi cắt quá hẹp (tight box) (IoU với gợi ý chuẩn chỉ đạt 0.35)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 12.7s cho 11 vật thể (1.2s/box)

### Hạng #2: `b4235ab3-b305d3e9.jpg` (Frame #1773) — Risk Score: **98.09/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=1773
- `[MISSING_OBJECT | CRITICAL]` [CCCL] Nghi bỏ sót 'traffic sign' ở vùng giữa đường (đồng thuận 100%, conf=0.80 vs t_c=0.67)
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #25665 trùng với Box #25658 ('car', IoU = 0.90)
- `[BOUNDARY_MISMATCH | HIGH]` Box #25654 ('traffic sign') nghi cắt quá hẹp (tight box) (IoU với gợi ý chuẩn chỉ đạt 0.30)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 10.8s cho 12 vật thể (0.9s/box)

### Hạng #3: `b84dbc8e-94bbc315.jpg` (Frame #1391) — Risk Score: **97.76/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** http://localhost:8080/tasks/33/jobs/30?frame=1391
- `[DUPLICATE_BOX | HIGH]` Nghi vẽ đúp Box #73817 trùng với Box #73812 ('traffic light', IoU = 0.87)
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_01 chỉ mất 18.8s cho 14 vật thể (1.3s/box)
