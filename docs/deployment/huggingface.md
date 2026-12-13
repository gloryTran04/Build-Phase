# Deploy SpotlightQC lên Hugging Face Spaces

Bản deploy chạy trên CPU miễn phí của Hugging Face (2 vCPU, 16 GB RAM), một container Docker chứa cả backend FastAPI lẫn giao diện React.

## 1. Đóng gói (làm trên máy, mỗi lần cập nhật code)

```bash
cd web && npm run build && cd ..
.venv/bin/python scripts/deploy/build_hf_space.py
```

Kết quả nằm ở `deploy/hf_space/` (khoảng 370 MB, đã có trong `.gitignore`), gồm:

- `src/`: code backend
- `web/dist`: bản build React
- `data/`: 2.000 ảnh team + 2.000 ảnh benchmark kèm nhãn và dự đoán
- `outputs/`: ranker và cache tín hiệu, để khởi động nhanh
- `models/yolo26m_6cls_bang_768.onnx`: model chấm ảnh mới
- `Dockerfile`, `requirements.txt`, `README.md` (metadata của Space)

## 2. Tạo tài khoản và Space (làm một lần)

1. Đăng ký tài khoản tại https://huggingface.co (miễn phí).
2. Vào Settings → Access Tokens → Create new token, chọn loại **Write**, rồi copy token.
3. Vào https://huggingface.co/new-space:
   - Space name: `spotlightqc-m13`
   - SDK: **Docker**, chọn template **Blank**
   - Hardware: **CPU basic (free)**
   - Visibility: xem mục 5

## 3. Đăng nhập và đẩy lên

```bash
pip install -U huggingface_hub
```

```bash
hf auth login
```

Dán token khi được hỏi. Token chỉ lưu trên máy bạn, đừng gửi token cho ai.

```bash
hf upload <ten-tai-khoan>/spotlightqc-m13 deploy/hf_space . --repo-type space
```

## 4. Chờ build và mở app

- Trên trang Space, tab **Logs** hiện quá trình build Docker. Lần đầu mất khoảng 5–10 phút.
- Khi trạng thái là **Running**, mở `https://<ten-tai-khoan>-spotlightqc-m13.hf.space`.

## 5. Public hay Private

- Dữ liệu demo là ảnh BDD100K, chỉ được dùng cho nghiên cứu, không thương mại.
- **Private:** chỉ bạn (và thành viên organization) xem được. Muốn cho ban tổ chức xem thì tạo Organization rồi mời họ vào.
- **Public:** ai có link đều xem được. Nên ghi rõ nguồn BDD100K và mục đích nghiên cứu (README của Space đã ghi).

## 6. Lưu ý khi chạy

- Ảnh mới được chấm khoảng 3–6 giây/ảnh trên CPU free, tối đa 200 ảnh mới mỗi lô.
- Ổ đĩa của Space là tạm thời: khi Space restart, các lô đã upload và các chỉnh sửa sẽ mất. Muốn giữ lại thì xuất file trước.
- Space miễn phí tự ngủ sau khoảng 48 giờ không ai truy cập. Lần mở tiếp theo mất khoảng 1 phút để khởi động lại.

## 7. Cập nhật

- Sửa code xong thì chạy lại bước 1 và lệnh `hf upload` ở bước 3. Space sẽ tự build lại.
- Muốn đổi sang model cross-fit của Vinh:
  1. Xuất `final_yolo26m_da.pt` sang ONNX với `end2end=False` và `imgsz=768`.
  2. Đặt file vào `models/`.
  3. Sửa `inference.model_path` trong `configs/config.yaml` (hoặc trong script đóng gói).
  4. Chạy lại bước 1 và bước 3.
