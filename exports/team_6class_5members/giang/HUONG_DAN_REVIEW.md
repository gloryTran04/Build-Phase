# Gói Duyệt Nhãn `giang` (400 ảnh BDD100K Gốc — 6 Class)

- **Nguồn dữ liệu:** Bộ nhãn gốc `BDD100K` nguyên bản (chưa tiêm lỗi giả lập).
- **6 Class giữ nguyên:** `car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus`
- **Đã lọc bỏ:** 4 lớp hiếm (`train`, `motorcycle`, `rider`, `bicycle`), giữ nguyên 100% tọa độ các box còn lại.

## Cách 1: Kéo lên CVAT để duyệt & sửa trực tiếp
1. Mở CVAT (`http://localhost:8080`) -> **Create Task**.
2. Tạo 6 label: `car`, `traffic sign`, `traffic light`, `pedestrian`, `truck`, `bus` (mỗi label thêm checkbox `occluded`, `truncated`).
3. Kéo toàn bộ thư mục `images/` vào Task.
4. Sau khi tạo Task xong -> **Upload annotations -> CVAT 1.1** -> chọn file `annotations_cvat.xml`.
5. Mở `spotlight_review_queue.csv` từ trên xuống dưới (đã xếp sẵn từ ảnh rủi ro cao nhất xuống thấp nhất) để sửa ưu tiên **80 ảnh đầu (Top 20%)**.

## Cách 2: Mở bằng SpotlightQC Web UI (Tab 3)
1. Mở SpotlightQC -> vào **Tab 3 (Kiểm duyệt Batch Mới)**.
2. Upload file `annotations_bdd100k.json` (hoặc `annotations_cvat.xml`) và `predictions.parquet`.
