# Kiến trúc SpotlightQC

## Tổng quan

SpotlightQC tách thành bốn tầng, phụ thuộc một chiều từ trên xuống:

```
web/ (React)  ──HTTP──▶  src/api        Giao tiếp HTTP: routers, schemas, serializers
                              │
                              ▼
                         src/workspace  Tầng service: dataset đang mở, hàng đợi, chỉnh sửa, upload
                              │
             ┌────────────────┼──────────────────┬───────────────┐
             ▼                ▼                  ▼               ▼
        src/signals      src/ranker        src/guideline   src/cvat_bridge, src/inference
        (bắt lỗi)        (xếp hạng, AL)    (hồ sơ quy tắc) (tích hợp ngoài)
             │                │
             └──────┬─────────┘
                    ▼
  src/schemas.py, src/config.py, src/geometry.py, src/data   Mô hình dữ liệu, cấu hình, hình học box, parser
```

- Tầng lõi (`signals`, `ranker`, `guideline`, `data`) không biết gì về HTTP, nên dùng chung được cho web, CLI (`python -m src.cli`), script benchmark và notebook.
- `src/workspace` giữ trạng thái phiên làm việc; `src/api` chỉ chuyển request thành lời gọi service và trả JSON.

## Luồng xử lý một bộ dữ liệu

1. **Nạp** (`workspace/loaders.py`, `data/bdd100k_parser.py`): đọc nhãn BDD100K JSON hoặc CVAT XML và dự đoán detector (parquet) thành `FrameRecord`.
2. **Ngữ cảnh lô** (`signals/extractor.build_batch_signal_context`): thống kê hình học theo lớp, ngưỡng Confident Learning theo miền, mốc tốc độ gán.
3. **Tín hiệu từng ảnh** (`signals/extractor.extract_single_frame_signals`):
   - `model_disagreement.py`: so nhãn với dự đoán full-frame và SAHI (sót vật thể, nhầm lớp, lệch khung, hộp thừa).
   - `cccl_confident_learning.py`: Confident Learning trên đồng thuận nhiều mô hình.
   - `geometry_rules.py`: luật hình học tự hiệu chỉnh theo lô (trùng hộp, thiếu cờ che khuất/cắt mép, phối cảnh).
   - `scene_and_telemetry.py`, `prelabel_diff.py`: bối cảnh khó (đêm, mưa), tốc độ gán, sai khác so với pre-label.
   - `domain_adaptation.py`: ngưỡng theo cặp (lớp, miền).
   - `sam_refiner.py` (tuỳ chọn): MobileSAM xác nhận lại ca che khuất/cắt mép trên 3-5% ảnh ứng viên.
4. **Phạm vi guideline** (`guideline/profile.py`): bỏ cảnh báo mà guideline đang dùng không yêu cầu sửa.
5. **Xếp hạng** (`ranker/meta_ranker.py`): ensemble GBDT trên ~45 đặc trưng, cho điểm 0-100 và độ bất định.
6. **Hàng đợi** (`ranker/triage_queue.py`): sắp xếp, gắn mức ưu tiên, link CVAT, ước tính thời gian và điểm dừng an toàn.
7. **Phản hồi** (`ranker/active_learning.py`): mỗi lần người duyệt xác nhận, báo giả hay sửa box, ảnh đó được chấm lại ngay (`DatasetBundle.rescore_single_frame`) và thứ tự phần còn lại được cập nhật.

## API

`src/api/app.py` tạo ứng dụng (`create_app`), gắn CORS theo biến môi trường `SPOTLIGHTQC_CORS_ORIGINS`, các router và giao diện React đã build. `src/api/server.py` là điểm vào ASGI (`uvicorn src.api.server:app`). Mọi route khai báo kiểu đầu vào (`src/api/schemas/requests.py`) và đầu ra (`src/api/schemas/responses.py`), nên `/docs` mô tả đầy đủ dữ liệu trả về.

| Router | Đường dẫn | Chức năng |
| :--- | :--- | :--- |
| `system` | `/api/health`, `/api/inference/status` | Trạng thái dịch vụ, detector trực tiếp |
| `datasets` | `/api/datasets`, `/api/datasets/switch`, `/api/workspace/summary` | Danh sách dataset, chuyển dataset, KPI và đường cong ngân sách |
| `frames` | `/api/frames`, `/api/frames/{id}/...`, `/api/images/{id}`, `/api/prelabel-diff` | Hàng đợi, chi tiết ảnh, sửa box, sửa nhanh, phản hồi |
| `batch` | `/api/batch/upload`, `/api/batch/upload-job`, `/api/batch/jobs/{id}` | Tải lô mới, chạy detector nền |
| `guideline` | `/api/guideline`, `/api/guideline/apply`, `/api/guideline/parse-docx` | Hồ sơ guideline |
| `cvat` | `/api/cvat/connect`, `/api/cvat/pull-job`, `/api/cvat/push-issues` | Đồng bộ với CVAT |
| `export` | `/api/export/{fmt}` | Xuất BDD100K JSON, CVAT XML, YOLO, CSV |

Tài liệu OpenAPI tự sinh tại `/docs` khi server chạy.

## Tầng workspace

| Module | Vai trò |
| :--- | :--- |
| `workspace/manager.py` | `SpotlightQCWorkspaceManager`: chuyển dataset, áp guideline, nhận upload, kéo job CVAT. Một instance cho mỗi tiến trình (`get_workspace_manager`). |
| `workspace/catalog.py` | Danh mục dataset có sẵn trên máy và dataset mặc định. |
| `workspace/bundle.py` | `DatasetBundle`: một dataset đã nạp, gồm đặc trưng, hàng đợi, chỉnh sửa của người duyệt (lưu ra `outputs/webapp_edits_*.json`) và chấm lại một ảnh. |
| `workspace/smart_fix.py` | Gợi ý cách sửa cho từng vùng nghi lỗi (đổi nhãn, thêm/xoá box, bật cờ, khớp khung). |
| `workspace/reports.py` | Kiểm định 12 bộ bắt lỗi, đường cong ngân sách duyệt, thống kê theo miền. |
| `workspace/uploads.py` | Đọc lô tải lên (CVAT XML, BDD100K JSON, zip) và chạy detector trực tiếp cho ảnh chưa có dự đoán. |
| `workspace/loaders.py` | Nạp đáp án, dự đoán parquet, cache ảnh đã parse (dùng cho bản chạy trong trình duyệt). |
| `workspace/detectors.py` | Danh mục 12 bộ bắt lỗi hiển thị trên giao diện. |

Dataset được nhận tự động nếu có file: bộ 2.000 ảnh của nhóm và bộ benchmark trong `data/`, task mẫu trong `examples/sample_task_100` (luôn có trong repo).

## Giao diện web

`web/` là ứng dụng React + TypeScript (Vite, Tailwind, bảng màu Zinc, icon Lucide), song ngữ Việt/Anh (`web/src/i18n.tsx`). Các trang: bàn duyệt (`TriageWorkstationPage`), bảng hàng đợi, phân tích 12 bộ bắt lỗi, so sánh pre-label, guideline, đồng bộ CVAT và upload.

Hai chế độ chạy cùng một mã giao diện:

- **Server:** `web/src/api/client.ts` gọi FastAPI qua HTTP.
- **Tĩnh, không cần server:** `web/src/runtime/` khởi động Pyodide trong Web Worker và chạy nguyên backend Python qua `src/web_runtime/bridge.py`. Build bằng `scripts/deploy/build_web_static.py`, host miễn phí trên Vercel.

## Cấu hình

Mọi ngưỡng nằm trong `configs/config.yaml` (đọc qua `src/config.load_config`): ngưỡng theo lớp và theo điều kiện ánh sáng, bộ bắt lỗi bật/tắt, luật hình học, MobileSAM, ngân sách duyệt, detector trực tiếp. Guideline áp lên cấu hình này mà không sửa file.

## Kiểm thử

- `tests/` gồm unit test cho từng bộ tín hiệu, ranker, guideline, CVAT, detector ONNX, notebook và test end-to-end cho API.
- Test API chạy trên task mẫu nên chạy được ở mọi nơi; test cần bộ 2.000 ảnh tự bỏ qua khi thiếu dữ liệu.
- `web/src/**/*.test.ts` (Vitest): hình học box dùng cho khung so sánh, bản dịch và chuỗi gợi ý sửa.
- CI (`.github/workflows/ci.yml`): ruff, mypy, pytest; ESLint, Vitest, build web.

## Quyết định thiết kế

- **Xếp hạng thay vì phân loại đúng/sai:** người duyệt có ngân sách giới hạn, nên mục tiêu là đưa ảnh lỗi lên đầu (Recall@K), không phải một ngưỡng cố định.
- **Giải thích được:** mỗi điểm rủi ro kèm vùng nghi lỗi, lý do bằng tiếng Việt và thao tác sửa đề xuất.
- **Không dùng thời gian gán làm tín hiệu chính:** dữ liệu CVAT thật thường không có thời gian theo ảnh, nên số liệu báo cáo dùng cấu hình không có tín hiệu này.
- **MobileSAM tuỳ chọn:** cần GPU và trọng số lớn; tắt mặc định để kết quả tái lập được trên máy CPU.
- **Dữ liệu ngoài git:** ảnh và trọng số mô hình tải riêng; repo chỉ giữ task mẫu nhỏ.
