# SpotlightQC — Reviewer Prioritization Assistant (M13)

Công cụ kiểm duyệt nhãn 2D bounding box cho dữ liệu giao thông (BDD100K, CVAT). SpotlightQC chấm điểm rủi ro cho từng ảnh, xếp các ảnh dễ sai nhãn nhất lên đầu hàng đợi, khoanh đúng vùng nghi lỗi, giải thích lý do và gợi ý cách sửa. Nhờ vậy người duyệt không phải soi lại toàn bộ bộ dữ liệu.

- Bản chạy trực tuyến: https://build-phase-bang-deploy-2.onrender.com/
- Video demo: https://drive.google.com/file/d/16ciY0GsppDBAduFlbqHZQYdoqMWQNAoH/view

## Kết quả chính

Đo trên 2.000 ảnh BDD100K thật (6 lớp), ngân sách duyệt 20% số ảnh, cấu hình triển khai thật (không dùng tín hiệu thời gian gán):

| Phương pháp | Bắt lỗi ở top 20% | Lỗi an toàn ở top 20% | Độ chính xác ở top 20% |
| :--- | :---: | :---: | :---: |
| Chọn ngẫu nhiên 20% | 18,8% | 23,0% | 18,3% |
| Một mô hình YOLO (đếm bất đồng) | 23,7% | 25,7% | 23,0% |
| SpotlightQC, xếp hạng tĩnh | 64,2% | 67,6% | 62,3% |
| **SpotlightQC + Domain Adaptation + Active Learning** | **67,5%** | **74,3%** | **65,5%** |

- Ở 5% đầu hàng đợi, 87% số ảnh có lỗi thật. Ước tính tiết kiệm khoảng 88% thời gian rà soát so với duyệt toàn bộ.
- Thích nghi miền (chỉ học ảnh ban ngày, chấm ảnh đêm/mưa, 1.193 ảnh): bắt lỗi ở top 20% tăng từ 50,6% lên 52,4% với Domain Adaptation, lên 56,6% khi thêm Active Learning.
- Phương pháp đo: lỗi được cài có kiểm soát vào nhãn gốc để có đáp án. Chi tiết, ablation từng luồng tín hiệu và 12 bộ bắt lỗi nằm trong [outputs/M13_FINAL_EVALUATION_SCORECARD.md](outputs/M13_FINAL_EVALUATION_SCORECARD.md).

## Cách hoạt động

```mermaid
flowchart LR
    A[Nhãn người gán<br/>CVAT XML / BDD100K JSON] --> S
    P[Dự đoán detector<br/>YOLO26m + RT-DETR + SAHI] --> S
    subgraph S[Bộ tín hiệu]
        S1[Bất đồng mô hình]
        S2[CCCL / Confident Learning]
        S3[Luật hình học và thuộc tính]
        S4[Bối cảnh và telemetry]
        S5[MobileSAM, tuỳ chọn]
    end
    S --> R[Meta-ranker<br/>ensemble GBDT + DA]
    G[Guideline .docx] --> S
    R --> Q[Hàng đợi ưu tiên<br/>điểm 0-100, lý do, gợi ý sửa]
    Q --> UI[Web app React]
    UI -- sửa box, phản hồi --> AL[Active Learning] --> R
    UI --> X[Xuất CVAT / BDD100K / YOLO<br/>đẩy issue về CVAT]
```

1. **Tín hiệu:** mỗi ảnh được soi bởi 12 bộ bắt lỗi (sót vật thể, nhầm lớp, lệch khung, hộp thừa, hộp trùng, thiếu cờ che khuất/cắt mép, kích thước bất thường, xoá nhầm pre-label...).
2. **Xếp hạng:** meta-ranker gộp các đặc trưng thành điểm rủi ro; Domain Adaptation hiệu chỉnh ngưỡng theo miền (ngày, đêm, mưa).
3. **Duyệt:** người duyệt làm việc theo hàng đợi, sửa box trực tiếp; mỗi phản hồi cập nhật lại thứ tự (Active Learning).
4. **Guideline:** đọc file hướng dẫn gán nhãn `.docx`, bật/tắt và chỉnh ngưỡng từng loại lỗi theo đúng guideline dự án.

Chi tiết kiến trúc: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Chạy thử

Yêu cầu: Python 3.10+, Node.js 20.19+ (khuyên dùng 22).

```bash
make install      # tạo .venv và cài thư viện
make web          # build giao diện React
make serve        # mở http://127.0.0.1:8000
```

Repo có sẵn task mẫu 100 ảnh ([examples/sample_task_100](examples/sample_task_100)) nên clone về là chạy được ngay. Bộ dữ liệu 2.000 ảnh và trọng số mô hình không nằm trong git; đặt chúng vào `data/` và `models/` thì web tự nhận thêm.

Hai bộ 200 ảnh và 1.000 ảnh cân bằng trong `data/exports/` lưu bằng Git LFS; chạy `git lfs pull` để tải, web sẽ tự hiện thêm hai bộ này.

Chạy bằng Docker:

```bash
docker build -t spotlightqc .
docker run -p 8000:8000 spotlightqc
```

## Cấu trúc thư mục

```
src/
  api/            FastAPI: app factory, routers theo chức năng, schema đầu vào/đầu ra
  workspace/      Tầng service: dataset, hàng đợi, gợi ý sửa, báo cáo, upload
  signals/        12 bộ bắt lỗi: bất đồng mô hình, CCCL, hình học, bối cảnh, DA, MobileSAM
  ranker/         Meta-ranker, hàng đợi ưu tiên, Active Learning
  guideline/      Hồ sơ guideline và bộ đọc .docx
  inference/      Detector ONNX chạy CPU cho ảnh tải lên
  cvat_bridge/    Đọc/ghi CVAT XML, đồng bộ job và issue với CVAT
  data/           Parser BDD100K/COCO, bộ sinh lỗi cho benchmark
  evaluation/     Chỉ số Recall@K, Lift, thời gian tiết kiệm
  web_runtime/    Chạy nguyên backend trong trình duyệt (Pyodide) cho bản host tĩnh
web/              Giao diện React + TypeScript (Vite, Tailwind)
configs/          config.yaml: ngưỡng tín hiệu, ngân sách, detector
examples/         Task mẫu 100 ảnh kèm đáp án
scripts/
  data/           Dựng bộ dữ liệu, gói review cho từng thành viên, cross-fit
  evaluation/     Benchmark đầy đủ, kiểm tra môi trường
  deploy/         Build Hugging Face Space, bản web tĩnh
notebooks/        Huấn luyện detector và DA trên Colab
outputs/          Báo cáo benchmark đã chạy
docs/             Kiến trúc, DA/AL, triển khai, kế hoạch nhóm
tests/            Unit test và test end-to-end cho API
```

## Phát triển

```bash
make install-dev
make lint         # ruff, mypy, ESLint, TypeScript
make test         # pytest + Vitest
make dev          # API tự reload + Vite hot reload
make evaluate     # chạy lại toàn bộ benchmark (cần data/)
```

CI trên GitHub Actions chạy lint, kiểm tra kiểu, test Python và web, build web cho mỗi pull request.

MobileSAM là bước tuỳ chọn: cài `requirements-sam.txt`, đặt `models/mobile_sam.pt` rồi bật `signals.sam_refiner.enabled` trong `configs/config.yaml`.

## Tài liệu

- [Kiến trúc hệ thống](docs/ARCHITECTURE.md)
- [Domain Adaptation và Active Learning](docs/domain-adaptation-active-learning.md)
- [Triển khai lên Hugging Face](docs/deployment/huggingface.md) · [Cloud Run](docs/deployment/cloud-run.md)
- [Kế hoạch tổng thể](docs/planning/master-plan.md)

## Nhóm 051

Trần Quang Vinh, Phạm Công Bằng, Nguyễn Thị Hương Giang, Vũ Minh Châu, Trần Trọng Thái.
