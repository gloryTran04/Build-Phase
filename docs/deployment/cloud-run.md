# Deploy SpotlightQC lên Google Cloud Run (qua Cloud Shell, không cài gì lên máy)

App chạy 24/7 tại một link `https://spotlightqc-....run.app`. Không ai dùng thì instance tự tắt, không tính tiền. Người đầu tiên mở lại sau thời gian rảnh chờ khoảng 30–60 giây.

## 0. Đóng gói (trên máy, mỗi lần cập nhật code)

```bash
cd web && npm run build && cd ..
.venv/bin/python scripts/deploy/build_hf_space.py --zip
```

Kết quả: `deploy/hf_space.zip` (khoảng 330 MB, đã có trong `.gitignore`).

## 1. Chuẩn bị project (làm một lần)

1. Mở https://console.cloud.google.com, chọn hoặc tạo project (ví dụ `spotlightqc-m13`) và ghi lại **Project ID**.
2. Vào **Billing**: nếu tài khoản billing đã bị đóng sau khi hết trial thì bấm **Reactivate / Upgrade** và gắn thẻ, sau đó liên kết billing với project.
3. Vào **Billing → Budgets & alerts**, tạo ngân sách 1 USD để có email cảnh báo nếu phát sinh phí.

## 2. Upload gói lên Cloud Shell

1. Trên console, bấm biểu tượng **Activate Cloud Shell** (`>_`) ở góc trên bên phải.
2. Trong Cloud Shell, bấm menu ⋮ → **Upload**, chọn file `deploy/hf_space.zip` trên máy.

## 3. Deploy (dán vào Cloud Shell)

Thay `PROJECT_ID` bằng Project ID của bạn:

```bash
gcloud config set project PROJECT_ID
```

```bash
rm -rf spotlightqc && unzip -q hf_space.zip -d spotlightqc && cd spotlightqc && gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

```bash
gcloud run deploy spotlightqc --source . --region asia-southeast1 --port 7860 --cpu 2 --memory 4Gi --min-instances 0 --max-instances 1 --concurrency 40 --timeout 900 --allow-unauthenticated
```

- Nếu được hỏi tạo Artifact Registry repository `cloud-run-source-deploy` thì gõ `Y`.
- Build mất khoảng 5–10 phút. Xong sẽ hiện dòng `Service URL: https://spotlightqc-....run.app`.

## 4. Vì sao chọn các tham số này

| Tham số | Lý do |
|---|---|
| `--memory 4Gi --cpu 2` | App dùng khoảng 1,5 GB RAM; file upload cũng nằm trong RAM của Cloud Run |
| `--max-instances 1` | Mọi người dùng chung một bản dữ liệu và chi phí không nhân lên |
| `--min-instances 0` | Không ai dùng thì không tính tiền |
| `--timeout 900` | Đủ cho lần upload lớn |
| `asia-southeast1` | Singapore, gần Việt Nam |

## 5. Chi phí dự kiến

- Phần chạy app nằm trong Free Tier hằng tháng của Cloud Run nếu chỉ dùng để demo.
- Lưu ảnh Docker khoảng 1 GB trong Artifact Registry tốn khoảng 0,05 USD/tháng.

## 6. Lưu ý

- Bộ nhớ của Cloud Run là tạm thời: khi instance tắt, các lô đã upload và các chỉnh sửa mất hết. Muốn giữ lại thì xuất file trước.
- Link public, không có đăng nhập. Không đưa dữ liệu thật hay token CVAT của công ty vào.

## 7. Cập nhật hoặc xoá

- **Cập nhật:** đóng gói lại (bước 0), upload zip mới (bước 2), rồi chạy lại lệnh thứ hai và thứ ba ở bước 3.
- **Thi xong, xoá để về 0 đồng:**

```bash
gcloud run services delete spotlightqc --region asia-southeast1
```

```bash
gcloud artifacts repositories delete cloud-run-source-deploy --location asia-southeast1
```
