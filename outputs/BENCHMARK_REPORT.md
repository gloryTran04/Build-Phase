# BÁO CÁO KẾT QUẢ THỰC NGHIỆM MVP — ĐỀ TÀI M13 (SpotlightQC)

- **Tổng số ảnh kiểm thử (BDD100K schema):** `500` frames
- **Số ảnh chứa lỗi thực tế:** `104` frames (20.8%)
- **Thời gian chạy toàn bộ pipeline trên MacBook Intel i5 (8GB RAM):** `13.2 giây`

## 1. Bảng Đối Chứng Chỉ Số M13 (Baseline → Pilot)

| Phương pháp | Recall lỗi @ Top 10% | **Recall lỗi @ Top 20%** | Safety Recall @ Top 20% | Precision @ Top 20% | **Review Time Saved (Top 20%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Random Spot-Check 20% | 8.7% | 20.2% | 19.6% | 21.0% | 80.5% |
| Baseline 2: Box-Count Heuristic | 13.5% | 21.1% | 16.1% | 22.0% | 72.9% |
| Baseline 3: Single-Model YOLO (Naive) | 17.3% | 27.9% | 26.8% | 29.0% | 76.4% |
| **Pilot: SpotlightQC (4-Signal + GBDT)** | 48.1% | **93.3%** | 92.9% | 97.0% | **87.3%** |

## 2. Điểm Nhấn Phân Tích
- **Vượt trội hoàn toàn so với Spot-check ngẫu nhiên:** Tại cùng ngân sách kiểm tra Top 20% hàng đợi, **SpotlightQC** bắt được **93.3%** tổng số ảnh lỗi (gấp **4.66 lần** so với Random `20.2%`).
- **Khắc phục triệt để bẫy báo giả của YOLO đơn thuần:** Phương pháp Naive Single-Model chỉ đạt `27.9%` do bị lóa đèn ban đêm/mưa đánh lừa và bỏ sót vật thể nhỏ/lỗi thuộc tính `occluded`. SpotlightQC vọt lên **93.3%** (và bắt tới **92.9%** lỗi nghiêm trọng về an toàn giao thông!).
- **Tiết kiệm thời gian kiểm duyệt (`Review Time Saved`):** Nhờ chỉ cần duyệt Top 20% kết hợp khoanh sáng đúng tọa độ lỗi (Spotlight Overlay), thời gian QC toàn batch giảm từ `238.3 phút` xuống còn `30.2 phút` (**tiết kiệm 87.3% thời gian**).

## 3. Ví dụ Top 3 Ảnh Đầu Hàng Đợi Ưu Tiên (`outputs/ranked_review_queue.json`)

### Hạng #1: `bdd100k_val_0415.jpg` (Frame #415) — Risk Score: **99.57/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** https://app.cvat.ai/tasks/101/jobs/201?frame=415
- `[MISSING_OBJECT | CRITICAL]` Nghi bỏ sót 1 'pedestrian' ở vùng giữa đường (tâm x=565, y=456; Model hiệu chuẩn tự tin 88%)
- `[OCCLUSION_CONFLICT | MEDIUM]` Box #5 ('car') bị che khuất 66% bởi Box #9 nhưng đang để cờ occluded = False

### Hạng #2: `bdd100k_val_0481.jpg` (Frame #481) — Risk Score: **99.57/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** https://app.cvat.ai/tasks/101/jobs/201?frame=481
- `[MISSING_OBJECT | CRITICAL]` Nghi bỏ sót 1 'car' ở vùng bên phải (tâm x=1213, y=419; Model hiệu chuẩn tự tin 91%)
- `[OCCLUSION_CONFLICT | MEDIUM]` Box #7 ('pedestrian') bị che khuất 68% bởi Box #9 nhưng đang để cờ occluded = False
- `[RUSHED_ANNOTATION | MEDIUM]` Tốc độ gán nhanh bất thường: ann_02 chỉ mất 14.9s cho 10 vật thể (1.5s/box)

### Hạng #3: `bdd100k_val_0048.jpg` (Frame #48) — Risk Score: **99.49/100** (`CRITICAL`)
- 🔗 **CVAT Deep-Link:** https://app.cvat.ai/tasks/101/jobs/201?frame=48
- `[MISSING_OBJECT | HIGH]` Nghi bỏ sót 1 'car' ở vùng bên phải (tâm x=938, y=456; Model hiệu chuẩn tự tin 79%)
- `[BOUNDARY_MISMATCH | HIGH]` Box #3 ('truck') nghi vẽ quá rộng (loose box) (IoU với gợi ý chuẩn chỉ đạt 0.43)
- `[TRUNCATION_CONFLICT | MEDIUM]` Box #3 ('truck') chạm sát mép khung hình nhưng đang để cờ truncated = False
