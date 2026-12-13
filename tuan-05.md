# Nhật ký tuần 05 · 07/12 – 13/12/2026

**Link sản phẩm:** https://build-phase-bang-deploy-2.onrender.com/  
**Video demo:** https://drive.google.com/file/d/16ciY0GsppDBAduFlbqHZQYdoqMWQNAoH/view?usp=sharing  
**Lead tuần này:** Phạm Công Bằng (@Bangpham006, MSSV 2A202603134)  
**Đề tài Build Phase:** `M13` — **Reviewer Prioritization Assistant (SpotlightQC)** *(Mức độ: Nâng cao)*  
**Dữ liệu mục tiêu:** BDD100K (2D Object Detection — 10 class giao thông ADAS, bộ kiểm thử chuẩn hóa 4.000 ảnh) & CVAT  
**Link Repository Tool & Kế hoạch:** https://github.com/gloryTran04/Build-Phase · https://github.com/Bangpham006/Review-Assitant  
**Cập nhật gần nhất:** Buổi 2 — 13/12/2026

### Dự án đang làm gì? (Tóm tắt ngắn)
Nhóm xây dựng công cụ tự động phát hiện các ảnh giao thông bị gán nhãn sai (sót vật thể, lệch viền khung, vẽ trùng khung, gán thiếu cờ che khuất/cắt mép hoặc kích thước bất thường), sau đó xếp hạng và gom **Top 20%** ảnh có nguy cơ lỗi cao nhất lên đầu hàng đợi để người kiểm duyệt (reviewer) ưu tiên kiểm tra và sửa trước thay vì phải rà soát thủ công 100% bộ dữ liệu.

## Tổng kết (Buổi 2 · 13/12/2026)

### Kết quả nổi bật
| Soi 20% đầu hàng đợi | Soi 30% đầu hàng đợi | So với chọn ngẫu nhiên | Thời gian rà soát (ước tính) |
|:---:|:---:|:---:|:---:|
| bắt **82%** ảnh lỗi | bắt **95%** ảnh lỗi | hiệu quả gấp **4,1 lần** | giảm khoảng **87%** |

*Đo trên bộ demo 1.000 ảnh (200 ảnh lỗi) của web đang chạy.*

- **Đã làm:**
  - Đưa sản phẩm lên chạy trực tuyến; ở 50 ảnh đầu hàng đợi có tới **98%** là ảnh lỗi thật.
  - Trên bộ kiểm thử chuẩn **4.000 ảnh**, hiệu quả gấp khoảng **2,8 lần** chọn ngẫu nhiên; direct recall tăng **+16,5 điểm** trên bộ 2.000 ảnh sau vòng tinh chỉnh 7.
  - Hoàn thành engine kiểm nhãn theo guideline, Domain Adaptation, Active Learning và các tính năng mới trên Web App; bộ test **50/50 PASS**.
  - Hoàn thành video demo sản phẩm.
- **Đang làm:**
  - Hoàn thiện và đóng gói hệ thống thành một bản thống nhất, clean code, bổ sung tài liệu hướng dẫn và kiểm thử kỹ trước khi demo.
  - Chuẩn bị cross-fit để đánh giá mô hình khách quan hơn.

## Công việc (Tiến độ Tuần 05 · Buổi 2)

| # | Nội dung công việc | Trạng thái | Ghi chú & Kết quả |
|---|---|---|---|
| 1 | Đưa sản phẩm lên chạy trực tuyến và nâng cấp **UI/UX** | ✅ 100% | Web đã chạy công khai: hàng đợi ưu tiên, khung soi phóng to, gợi ý sửa một cú bấm, 7 bộ phát hiện lỗi, xuất nhãn theo CVAT / BDD100K / YOLO |
| 2 | Xây **engine kiểm nhãn theo guideline** | ✅ 100% | Đọc trực tiếp file guideline `.docx`, bật/tắt và chỉnh ngưỡng từng loại lỗi, xếp hạng lại hàng đợi ngay |
| 3 | Tăng độ phủ bắt lỗi (vòng tinh chỉnh 7) | ✅ 100% | Direct recall tăng **+16,5 điểm** trên bộ 2.000 ảnh |
| 4 | Đo `Error Recall@20%` trên bộ kiểm thử chuẩn **4.000 ảnh** | ✅ 100% | Trên tập holdout, hiệu quả gấp khoảng **2,8 lần** chọn ngẫu nhiên ở mốc 20% |
| 5 | **Domain Adaptation** và **Active Learning** | ✅ 100% | Thử chỉ học ảnh ban ngày, chấm ảnh đêm/mưa: tỷ lệ bắt lỗi ở mốc 20% tăng thêm **6 điểm phần trăm** (phản hồi người duyệt mô phỏng) |
| 6 | Bổ sung tính năng trên Web App | ✅ 100% | Chạy mô hình trên ảnh tải lên, giao diện song ngữ Việt/Anh, bản chạy ngay trong trình duyệt; bộ test **50/50 PASS** |
| 7 | Quay **video demo** sản phẩm | ✅ 100% | Video khoảng 3 phút kèm thuyết minh và phụ đề |
| 8 | Xử lý lỗi **vẽ trùng khung** (`Duplicate Box`) | ✅ 100% | Đã hoàn thành đợt xử lý trong tuần, bộ phát hiện trùng khung đang chạy trên Web App |
| 9 | Tối ưu bắt lỗi **sót vật thể** và **lệch viền** | ✅ 100% | Đã hoàn thành đợt tối ưu trong tuần qua vòng tinh chỉnh 7 |

## Vướng mắc (Buổi 2)

Hiện nhóm không có vướng mắc nào đáng kể, các phần đang được hoàn thiện đúng theo kế hoạch.

## Câu hỏi cho Mentor (Buổi 2)

1. Với video demo khoảng 3 phút, nhóm nên nhấn vào phần nào để gây ấn tượng nhất: demo trực tiếp, kỹ thuật bên trong hay kết quả đo được ạ?

## Kế hoạch tiếp theo (Tuần 06)

- Hợp nhất mã nguồn thành một bản hoàn chỉnh, clean code và viết tài liệu hướng dẫn.
- Bấm giờ thực tế: duyệt tuần tự trên CVAT so với duyệt theo hàng đợi ưu tiên.
- Chuẩn bị Demo Day: slide, kịch bản thuyết trình và phần trả lời câu hỏi.

---

## Thành viên và phân công

| Thành viên | Vị trí | Phân công tuần 05 (Build Phase — M13 SpotlightQC) |
|---|---|---|
| Trần Quang Vinh (@gloryTran04, 2A202603054) | Rule Engine & Scoring | Điều phối tuần 05; tích hợp mô hình tách nền nhẹ hậu kiểm lỗi thiếu cờ che khuất/cắt mép; sửa thuật toán kiểm tra kích thước bất thường; trực tiếp xử lý lỗi vẽ trùng khung và thiết kế hướng tối ưu bắt lỗi sót vật thể, lệch viền |
| Phạm Công Bằng (@Bangpham006, 2A202603134) | DevOps, Kiến trúc & Web UI | Sửa lỗi sai và đóng gói chuẩn hóa bộ dữ liệu kiểm thử **4.000 ảnh** để chạy test thống nhất; vận hành kiểm thử tự động toàn hệ thống & đo `Error Recall@20%`; tái cấu trúc và nâng cấp chính giao diện **UI/UX** |
| Nguyễn Thị Hương Giang (@Giang0511, 2A202603233) | Data & Evaluation | Rà soát thủ công nhãn gốc (review ground truth) trên các tập ảnh nghi ngờ để ghi nhận ca nhiễu nhãn thật; phân loại mẫu báo nhầm theo từng nhóm lỗi (cắt mép, che khuất, kích thước) và tổng hợp bảng số liệu báo cáo |
| Vũ Minh Châu (@OmegaCode404, 2A202603102) | AI & Matching | Đối chiếu kết quả dự đoán với ground truth trên các ca khó (hộp nhỏ `<24px`, hai xe đỗ sát nhau); lọc danh sách ảnh mẫu thuộc cụm 333 ảnh sót vật thể / lệch viền bị che khuất để phục vụ căn chỉnh ngưỡng lọc |
| Trần Trọng Thái (@tranthai2402, 2A202604065) | CVAT Bridge & Web UI | Kiểm thử luồng trải nghiệm người dùng (UI/UX), đối chiếu hiển thị khung nhãn & hàng đợi Top 20% trên ảnh ground truth, tổng hợp các điểm bất tiện khi thao tác duyệt lỗi và phụ chỉnh sửa chi tiết hiển thị trên giao diện |

## Công việc (Tiến độ Tuần 05 · Buổi 1)

| # | Nội dung công việc | Trạng thái | Ghi chú & Kết quả |
|---|---|---|---|
| 1 | Rà soát lỗi sai & đóng gói chuẩn hóa bộ kiểm thử **4.000 ảnh** | ✅ 100% | Đã sửa sạch lỗi sai trong bộ test 4.000 ảnh và đóng gói lại để cả nhóm chạy kiểm thử trên cùng một chuẩn thống nhất |
| 2 | Kết hợp **mô hình tách nền nhẹ** hậu kiểm lỗi thiếu cờ che khuất / cắt mép | ✅ 100% | Độ chính xác tăng vượt trội so với tuần trước: **cắt mép đạt 90%**, **che khuất đạt 67%**, giảm báo nhầm từ **129 xuống còn 15 ca** (-88,4%) |
| 3 | Tinh chỉnh thuật toán kiểm tra **kích thước bất thường** | ✅ 100% | Khắc phục lỗi báo nhầm xe to ở gần camera hoặc xe quay ngang; kéo số ca báo sai trên ảnh sạch từ **136 xuống chỉ còn 3 ca** (-97,8%) |
| 4 | Chạy kiểm thử tự động toàn hệ thống & đo `Error Recall@20%` | ✅ 100% | Toàn bộ bài test hệ thống đều chạy **đạt (PASS)**; tỷ lệ gom đúng ảnh lỗi vào Top 20% hàng đợi review đạt **[XX,X%]** |
| 5 | Xử lý dứt điểm lỗi **vẽ trùng khung** (`Duplicate Box`) | 🟡 70% | Chuyển sang hướng sửa dứt điểm từng lỗi một; đang gỡ ca khó phân biệt khung vẽ trùng với 2 xe đỗ sát nhau (nhất là hộp nhỏ `<24px`) |
| 6 | Tối ưu bắt lỗi **sót vật thể** và **lệch viền** | 🟡 50% | Chuẩn bị phương án xử lý cụm **333 ảnh** lỗi (hơn một nửa bị che khuất khó phân biệt) |
| 7 | Nâng cấp **UI/UX** giao diện kiểm duyệt cho người dùng | 🟡 90% | Đang chỉnh sửa bố cục hiển thị và luồng thao tác để user sử dụng thuận tiện hơn |

Mức hoàn thành: ✅ xong **và đã qua kiểm tra** · 🟡 đang làm (ghi %) · ⛔ bị chặn (ghi lý do) · ⬜ chưa bắt đầu

## Tổng kết (Buổi 1 · 10/12/2026)

- **Đã làm:**
  - Sửa lại các lỗi sai trong bộ dữ liệu kiểm thử **4.000 ảnh** và đóng gói lại đồng bộ để cả nhóm chạy test thống nhất.
  - Kết hợp thêm **mô hình tách nền nhẹ** để kiểm tra lại các vùng nghi ngờ, giúp bắt lỗi gán thiếu cờ che khuất/cắt mép chính xác hơn hẳn tuần trước (**cắt mép đạt 90%**, **che khuất đạt 67%**, giảm số ca báo nhầm từ **129 xuống còn 15 ca**).
  - Sửa lại phần kiểm tra **kích thước bất thường** để không báo nhầm các trường hợp xe to ở gần hoặc xe quay ngang, kéo số ca báo sai trên ảnh sạch từ **136 xuống chỉ còn 3 ca**.
  - Toàn bộ bài test hệ thống đều chạy đạt và tỷ lệ gom đúng ảnh lỗi vào Top 20% hàng đợi review đạt **[XX,X%]**.
- **Đang làm:**
  - Chuyển chiến lược sang **xử lý dứt điểm từng loại lỗi một** thay vì sửa gộp để tránh ảnh hưởng chéo làm hỏng các phần đã ổn định.
  - Tập trung xử lý lỗi **vẽ trùng khung** (tránh nhầm lẫn với trường hợp hai xe thật đỗ sát nhau) và chuẩn bị tối ưu tiếp phần bắt lỗi **lệch viền**, **sót nhãn**.
  - Chỉnh sửa và hoàn thiện lại phần **UI/UX** để người dùng thao tác thuận tiện hơn.

## Vướng mắc

1. **Nghẽn ở 2 nhóm lỗi chiếm số lượng nhiều nhất — Sót vật thể và Lệch viền (333 ảnh):** Trong cụm này có hơn một nửa số trường hợp vật thể bị che khuất một phần, khiến model rất khó phân biệt chính xác giữa nhãn lỗi và trường hợp che khuất tự nhiên.
2. **Khó phân biệt lỗi vẽ trùng khung ở vật thể nhỏ (`<24px`):** Với các hộp kích thước nhỏ dưới `24px`, thuật toán rất dễ nhầm lẫn giữa một vật thể bị vẽ đè 2 khung với 2 vật thể thật đứng sát nhau ở xa.
3. **Nhiễu từ dữ liệu nhãn gốc (Ground Truth):** Nhãn gốc của bộ ảnh thực tế vẫn tồn tại một số lỗi bỏ sót của người gán nhãn thật, nên nhiều ca hệ thống bắt đúng lỗi thực tế lại bị bộ chấm tự động tính thành báo nhầm (False Positive).

## Link liên quan

- Link sản phẩm: https://build-phase-bang-deploy-2.onrender.com/
- Video demo: https://drive.google.com/file/d/16ciY0GsppDBAduFlbqHZQYdoqMWQNAoH/view?usp=sharing
- Repo công cụ & mã nguồn chính: https://github.com/gloryTran04/Build-Phase
- Repo bản mẫu MVP: https://github.com/Bangpham006/Review-Assitant

## Câu hỏi cho Mentor

1. Hiện tại hướng đi sửa dứt điểm từng lỗi nhỏ giúp giảm số ca báo nhầm rất rõ rệt, nhưng điểm xếp hạng tổng thể (`Recall@20%`) lại tăng khá chậm. Theo Mentor, nhóm nên tiếp tục dọn sạch từng lỗi nhỏ trước để giữ nền tảng ít nhiễu, hay nên dồn lực xử lý ngay 2 lỗi chiếm tỷ trọng lớn nhất là **sót vật thể** và **lệch viền** (333 ảnh) để kéo điểm chính lên trước ạ?
2. Sau khi hoàn thiện thành phẩm cuối cùng, tất cả các nhóm đều phải quay video demo hay chỉ những nhóm được chọn trình bày trong buổi **Demo Day** mới cần quay video demo và nộp báo cáo ạ?

## Kế hoạch tiếp theo (Buổi 2 · Cuối tuần 05)

- Chốt phương án xử lý lỗi vẽ trùng khung (đặc biệt nhóm hộp nhỏ `<24px`) mà không làm tăng báo nhầm trên các xe đỗ sát nhau.
- Bắt tay vào tối ưu trực tiếp 2 nhóm lỗi lớn nhất (**sót vật thể** và **lệch viền** — 333 ảnh) theo định hướng chốt với Mentor để cải thiện mạnh chỉ số `Recall@20%`.
- Hoàn thiện đợt nâng cấp UI/UX trên Web App để sẵn sàng cho luồng trải nghiệm người dùng và chuẩn bị tài liệu tổng kết/demo.
