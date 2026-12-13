import { createContext, useContext } from "react";
import type { SmartFixDescriptor } from "./types/qc";

export type Lang = "en" | "vi";
export type TFn = (key: string, vars?: Record<string, string | number>) => string;

export const LANG_STORAGE_KEY = "spotlightqc.lang";

/**
 * Vietnamese dictionary keyed by the English source string.
 * Missing keys fall back to English, so new UI text never renders blank.
 * Technical tokens (issue codes, tiers, class names, file formats) stay untranslated.
 */
export const VI: Record<string, string> = {
  "Browser edition: the scoring engine runs on this device. Files you upload never leave your browser.":
    "Bản chạy trên trình duyệt: bộ chấm điểm chạy ngay trên máy này. File bạn tải lên không rời khỏi trình duyệt.",
  "Python runtime (WebAssembly)": "Môi trường Python (WebAssembly)",
  "Scientific libraries (NumPy, pandas, scikit-learn)": "Thư viện khoa học (NumPy, pandas, scikit-learn)",
  "Annotations, ensemble predictions and ranker": "Annotation, dự đoán ensemble và mô hình xếp hạng",
  "Loading 2,000 frames and scoring the queue": "Nạp 2.000 ảnh và chấm điểm hàng đợi",
  "Retry": "Thử lại",
  "First visit downloads about 90 MB and takes 40-90 s; later visits reuse the browser cache.":
    "Lần đầu tải khoảng 90 MB, mất 40-90 giây; các lần sau dùng lại bộ nhớ đệm của trình duyệt.",
  // App shell & filters
  "Ready — 12 defect detectors & 8-handle interactive box editor active":
    "Sẵn sàng — 12 bộ bắt lỗi và trình sửa box 8 chốt đang hoạt động",
  "Loading dataset '{id}'...": "Đang tải bộ dữ liệu '{id}'...",
  "Switched to {label} ({n} frames)": "Đã chuyển sang {label} ({n} ảnh)",
  "Triage & Interactive Box Editor": "Phân luồng & Sửa box trực tiếp",
  "Prioritized Queue Data Table": "Bảng hàng đợi ưu tiên",
  "12-Detector Coverage & Multi-Budget ROI": "Độ phủ 12 bộ bắt lỗi & ROI theo ngân sách",
  "Pre-Label vs Human Diff Inspector": "Soi khác biệt Pre-label và người gán",
  "CVAT Live Bridge & Batch Upload": "Kết nối CVAT & Tải lô dữ liệu",
  "Search frame ID, class, weather...": "Tìm mã ảnh, lớp, thời tiết...",
  "All Domains (4)": "Tất cả miền (4)",
  "All Tiers": "Tất cả mức",
  "All Members ({n})": "Tất cả thành viên ({n})",
  "Member: {name}": "Thành viên: {name}",
  "Edited Only": "Chỉ ảnh đã sửa",
  Reset: "Đặt lại",
  "J/K Queue": "J/K Hàng đợi",
  "N Draw": "N Vẽ",
  "M Ensemble": "M Ensemble",
  "Del Delete": "Del Xóa",
  "Ctrl+Z Undo": "Ctrl+Z Hoàn tác",

  // Sidebar
  "Triage & Box Editor": "Phân luồng & Sửa box",
  "Queue Data Table": "Bảng hàng đợi",
  "12-Detector & ROI": "12 bộ bắt lỗi & ROI",
  "Pre-Label Diff": "So khớp Pre-label",
  "CVAT Sync & Upload": "Đồng bộ CVAT & Tải lên",
  "Toggle Zinc Light / Dark theme": "Chuyển giao diện Sáng / Tối",
  "Interface language": "Ngôn ngữ giao diện",
  "Quality Assurance": "Kiểm định chất lượng",
  "Edited Frames": "Ảnh đã sửa",
  "AL Feedback": "Phản hồi AL",
  "Auto-Stop Rank": "Hạng dừng tự động",

  // Header
  "Review Slice:": "Lát cắt duyệt:",
  "Custom Top K%": "Tùy chọn Top K%",
  "Smart Auto-Stop ({pct}%)": "Dừng thông minh ({pct}%)",
  "Risk Score ≥ Threshold": "Điểm rủi ro ≥ Ngưỡng",
  "CRITICAL Tier Only": "Chỉ mức CRITICAL",
  "Full Batch (100%)": "Toàn bộ lô (100%)",
  "Top {pct}% ({n})": "Top {pct}% ({n})",
  "Switch to statistically safe stopping point": "Chuyển sang điểm dừng an toàn theo thống kê",
  "Auto-Stop {pct}%": "Dừng tự động {pct}%",
  "Export Dataset": "Xuất dữ liệu",
  "Full Dataset (with All In-App Fixes)": "Toàn bộ dữ liệu (kèm mọi bản sửa)",
  "BDD100K Cleaned (.json)": "BDD100K đã làm sạch (.json)",
  "YOLO 6-Class Labels (.zip)": "Nhãn YOLO 6 lớp (.zip)",
  "Active Review Slice ({n} frames)": "Lát cắt đang duyệt ({n} ảnh)",
  "Prioritized Triage Queue (.csv)": "Hàng đợi ưu tiên (.csv)",
  "Active Slice CVAT 1.1 (.xml)": "Lát cắt hiện tại CVAT 1.1 (.xml)",

  // KPI strip
  "Active Review Slice": "Lát cắt đang duyệt",
  "Est. {pct}% QA time saved ({a}m vs {b}m)": "Ước tính tiết kiệm {pct}% thời gian QA ({a} phút so với {b} phút)",
  "Ground-Truth Recall@K": "Recall@K theo đáp án",
  "Expected Defect Capture": "Tỷ lệ bắt lỗi kỳ vọng",
  "{pct}% defects caught": "Bắt được {pct}% lỗi",
  "{lift}x lift · Safety Recall {pct}%": "Gấp {lift} lần · Recall an toàn {pct}%",
  "Smart Stop @ #{rank} ({pct}%)": "Dừng thông minh tại #{rank} ({pct}%)",
  "12 Defect Detectors": "12 bộ bắt lỗi",
  "All 12 active": "Cả 12 đang bật",
  "{n} / 12 filtered": "Lọc {n} / 12",
  "Mean capture @ Top 20%: {pct}%": "Tỷ lệ bắt trung bình ở Top 20%: {pct}%",
  "Live Edits & Active Learning": "Sửa trực tiếp & Active Learning",
  "{e} edited · {v} AL votes": "{e} ảnh đã sửa · {v} phiếu AL",

  // Detector filter popover
  "Defect Detectors": "Bộ bắt lỗi",
  "All 12": "Cả 12",
  "Clear filter": "Bỏ lọc",

  // Detector catalog (from backend)
  "CCCL + Multi-View Consensus": "CCCL + Đồng thuận đa góc nhìn",
  "Ensemble + SAHI Disagreement": "Bất đồng Ensemble + SAHI",
  "CCCL False-Positive Check": "CCCL kiểm tra dương tính giả",
  "IoU & Containment Gap": "IoU & Độ lệch bao hàm",
  "Intra-Frame NMS Rule": "Luật NMS trong ảnh",
  "Depth Overlap Geometry": "Hình học chồng lấn theo chiều sâu",
  "Frame Border Rule": "Luật mép khung hình",
  "Micro-Box Geometry Filter": "Lọc box siêu nhỏ",
  "Scene Z-Score Geometry": "Z-score hình học theo cảnh",
  "Annotator Stopwatch Telemetry": "Đo thời gian gán nhãn",
  "Pre-Label vs Human Diff": "So khớp Pre-label và người gán",
  "Pre-Label Zero-Edit Telemetry": "Đo nộp không chỉnh Pre-label",
  "Relabel to consensus category": "Đổi nhãn sang lớp đồng thuận",
  "Insert missing consensus box": "Chèn box bị sót",
  "Delete unverified ghost box": "Xóa box ma",
  "8-Handle Drag Resize or Snap Contour": "Kéo 8 chốt hoặc khớp viền",
  "Remove duplicate overlapping box": "Xóa box trùng lặp",
  "Toggle occluded = true": "Bật occluded = true",
  "Toggle truncated = true": "Bật truncated = true",
  "Prune degenerate <4px box": "Xóa box suy biến < 4px",
  "Resize aspect-ratio outlier or Snap Box": "Chỉnh tỉ lệ bất thường hoặc khớp box",
  "Visual full-frame sign-off verification": "Rà soát toàn ảnh và ký duyệt",
  "Restore deleted pre-label box": "Khôi phục box Pre-label bị xóa",
  "Full-frame review & verification sign-off": "Duyệt toàn ảnh và ký xác nhận",

  // Smart-fix labels
  "Relabel → {cls}": "Đổi nhãn → {cls}",
  "+ Restore '{cls}'": "+ Khôi phục '{cls}'",
  "+ Add missing '{cls}'": "+ Thêm '{cls}' bị sót",
  "Delete box #{id}": "Xóa box #{id}",
  "Set occluded = true": "Bật occluded = true",
  "Set truncated = true": "Bật truncated = true",
  "Snap box #{id} to contour": "Khớp box #{id} theo viền",
  "Mark frame verified": "Đánh dấu ảnh đã duyệt",

  // Data table
  Rank: "Hạng",
  "Image ID": "Mã ảnh",
  Annotator: "Người gán",
  "Domain / Weather": "Miền / Thời tiết",
  Boxes: "Số box",
  "Triggered Detectors (12-Engine)": "Bộ bắt lỗi kích hoạt (12 bộ)",
  "Risk Score": "Điểm rủi ro",
  edited: "đã sửa",
  "Inspect & Edit": "Xem & Sửa",
  "Dataset Triage Queue Data Table": "Bảng dữ liệu hàng đợi kiểm duyệt",
  "Showing {n} filtered frames inside active {pct}% review slice ({m} slice frames).":
    "Đang hiển thị {n} ảnh đã lọc trong lát cắt duyệt {pct}% ({m} ảnh trong lát cắt).",
  "No frames match the active faceted filters.": "Không có ảnh nào khớp bộ lọc hiện tại.",
  "Page {p} of {total} ({rows} rows)": "Trang {p}/{total} ({rows} dòng)",
  Previous: "Trước",
  Next: "Sau",
  Prev: "Trước",

  // Pre-label diff
  "Pre-Label vs Submitted Human Diff Audit": "Kiểm tra khác biệt Pre-label và bản người gán nộp",
  "Pinpoints accidental box deletions (ACCIDENTAL_DELETION), suspect class overrides, and zero-edit rubber-stamp submissions.":
    "Chỉ ra box bị xóa nhầm (ACCIDENTAL_DELETION), đổi lớp đáng ngờ và bản nộp không chỉnh sửa (đóng dấu cao su).",
  "{n} flagged frames": "{n} ảnh bị đánh dấu",
  "Image ID / CVAT": "Mã ảnh / CVAT",
  "Pre-Label → Submitted": "Pre-label → Bản nộp",
  "Diff Findings": "Khác biệt phát hiện",
  Risk: "Rủi ro",
  Action: "Thao tác",
  "Scanning Pre-Label vs Human Diff across dataset...": "Đang so khớp Pre-label với bản người gán trên toàn bộ dữ liệu...",
  "Zero Pre-Label deletion or rubber-stamp conflicts remaining.": "Không còn ca xóa nhầm Pre-label hay nộp đóng dấu cao su.",
  "{a} → {b} boxes": "{a} → {b} box",
  "Restore in Editor": "Khôi phục trong trình sửa",

  // Analytics
  "Multi-Budget Defect Capture Gain Curve (Flexible Top K% vs Random Audit)":
    "Đường cong bắt lỗi theo ngân sách (Top K% linh hoạt so với duyệt ngẫu nhiên)",
  "Click any budget preset below to slice the review queue immediately.":
    "Bấm một mức ngân sách bên dưới để cắt hàng đợi duyệt ngay lập tức.",
  "Active: Top {pct}%": "Đang chọn: Top {pct}%",
  "Top {pct}% ({rec}% rec)": "Top {pct}% (recall {rec}%)",
  "Domain-Stratified Calibration Breakdown (4 Driving Sub-Domains)": "Thống kê theo 4 tiểu miền lái xe",
  "Operational Domain": "Miền vận hành",
  Frames: "Số ảnh",
  "Mean Risk": "Rủi ro trung bình",
  "Multi-Budget Review ROI Matrix": "Bảng ROI theo ngân sách duyệt",
  Slice: "Lát cắt",
  Recall: "Recall",
  Lift: "Hệ số gấp",
  Saved: "Tiết kiệm",
  "Top {pct}%": "Top {pct}%",
  "All 12 Defect Detectors — Live Coverage & Capture Matrix": "Cả 12 bộ bắt lỗi — Ma trận độ phủ & tỷ lệ bắt",
  "Click any detector row to filter the Triage Queue & Interactive Box Editor by that exact error type.":
    "Bấm vào một dòng để lọc hàng đợi và trình sửa box theo đúng loại lỗi đó.",
  "Detector Code": "Mã bộ bắt lỗi",
  "Signal Family": "Nhóm tín hiệu",
  "Flagged Frames": "Ảnh bị đánh dấu",
  "Capture @ Top 20%": "Bắt ở Top 20%",
  "Capture @ Top 30%": "Bắt ở Top 30%",
  "Capture @ Active ({pct}%)": "Bắt ở mức đang chọn ({pct}%)",
  "Direct In-App Smart Fix": "Sửa nhanh trong app",

  // CVAT & upload
  "Ingesting & scoring '{name}' across all 12 defect detectors...": "Đang nạp và chấm '{name}' qua cả 12 bộ bắt lỗi...",
  "Loaded {n} frames from {name}.": "Đã nạp {n} ảnh từ {name}.",
  // Guideline page
  Guideline: "Guideline",
  "Annotation Guideline Rules": "Quy tắc Guideline gán nhãn",
  "Could not load guideline: {err}": "Không tải được guideline: {err}",
  "Loading guideline...": "Đang tải guideline...",
  "Reading guideline {name}...": "Đang đọc guideline {name}...",
  "Extracted rules from {name}. Review them, then apply.": "Đã trích quy tắc từ {name}. Kiểm tra lại rồi bấm áp dụng.",
  "Guideline error: {err}": "Lỗi guideline: {err}",
  "Rescoring the active dataset with the guideline...": "Đang chấm lại bộ dữ liệu theo guideline...",
  "Guideline '{name}' applied: {n} of {total} frames flagged ({s}s).":
    "Đã áp dụng guideline '{name}': {n}/{total} ảnh bị gắn cờ ({s} giây).",
  "Active guideline": "Guideline đang dùng",
  "Start from preset": "Bắt đầu từ mẫu có sẵn",
  "Custom / imported": "Tùy chỉnh / nhập từ file",
  "Import guideline (.docx)": "Nhập guideline (.docx)",
  "Reads the Bounding Box section only; polygon and polyline rules are ignored.":
    "Chỉ đọc phần Bounding Box; bỏ qua quy tắc polygon và polyline.",
  "Select .docx file": "Chọn file .docx",
  Classes: "Lớp",
  required: "bắt buộc",
  "not mentioned": "không nhắc tới",
  "Min size": "Kích thước tối thiểu",
  "none (every size)": "không có (mọi kích thước)",
  "CVAT issues": "Loại issue CVAT",
  "These guideline fields are kept but not used by this engine yet: {f}":
    "Các trường sau được giữ lại nhưng engine hiện chưa dùng: {f}",
  "Guideline rules": "Quy tắc guideline",
  "Default (config.yaml)": "Mặc định (config.yaml)",
  "Thresholds tuned on the eval_2k benchmark; no guideline overrides.":
    "Ngưỡng đã tinh chỉnh trên benchmark eval_2k; không ghi đè theo guideline.",
  "Guideline V1 Balanced (24px)": "Guideline V1 Cân bằng (24px)",
  "Skip objects under 24px, occlusion overlap >= 35%, moderate boundary rules.":
    "Bỏ qua vật nhỏ hơn 24px, che khuất từ 35%, luật boundary vừa phải.",
  "Guideline V1 Strict (.docx)": "Guideline V1 Nghiêm ngặt (theo .docx)",
  "Follow the .docx literally: every object size, all 4 truncation edges, occlusion >= 20%.":
    "Bám sát .docx: mọi kích thước, cả 4 mép truncated, che khuất từ 20%.",
  "High-Recall Sweep": "Quét sâu tối đa (High-Recall)",
  "Catch as many errors as possible (>= 14px, looser missing/boundary/duplicate thresholds).":
    "Gom tối đa lỗi (từ 14px, nới ngưỡng thiếu box / boundary / box trùng).",
  "Missing Object": "Thiếu box",
  "Class Confusion": "Nhầm lớp",
  "Tight / Loose Boundary": "Box lỏng / chật",
  "Ghost / Hallucinated Box": "Box ma (không có vật)",
  "Unflagged Occlusion": "Thiếu cờ occluded",
  "Unflagged Border Truncation": "Thiếu cờ truncated",
  "Duplicate Overlapping Box": "Box trùng lặp",
  "Perspective / Aspect Outlier": "Box sai phối cảnh / tỷ lệ",
  "Reset to config.yaml": "Về mặc định config.yaml",
  "Rescoring...": "Đang chấm lại...",
  "Apply & rescore": "Áp dụng và chấm lại",
  "Classes in scope": "Lớp cần gán nhãn",
  "All classes in scope.": "Tất cả các lớp đều trong phạm vi.",
  "Missing-object and class-confusion alerts only for the selected classes.":
    "Chỉ báo thiếu box và nhầm lớp cho các lớp đã chọn.",
  Detectors: "Bộ bắt lỗi",
  "Guideline requires the occluded attribute": "Guideline yêu cầu thuộc tính occluded",
  "Guideline requires the truncated attribute": "Guideline yêu cầu thuộc tính truncated",
  "Minimum object size (px)": "Kích thước vật tối thiểu (px)",
  "0 = every size. Missing objects smaller than N x N px are not flagged.":
    "0 = mọi kích thước. Vật bị thiếu nhỏ hơn N x N px sẽ không bị báo.",
  "Good boundary IoU": "IoU box đạt chuẩn",
  "Box vs detector IoU below this counts as loose / tight.": "IoU giữa box và model thấp hơn mức này bị coi là lỏng / chật.",
  "4-edge offset ratio": "Tỷ lệ lệch 4 cạnh",
  "All 4 edges off by at least this ratio in the same direction.": "Cả 4 cạnh lệch cùng chiều ít nhất tỷ lệ này.",
  "Boundary min detector confidence": "Độ tin cậy model tối thiểu (boundary)",
  "Only trust detector boxes above this confidence.": "Chỉ tin box của model có độ tin cậy trên mức này.",
  "Duplicate IoU": "IoU box trùng",
  "Same-class boxes overlapping above this IoU are duplicates.": "Hai box cùng lớp chồng nhau trên mức IoU này là box trùng.",
  "Occlusion overlap ratio": "Tỷ lệ che khuất",
  "Overlap needed before a box must be marked occluded.": "Mức chồng lấn để box bắt buộc gắn occluded.",
  "Truncation border margin (px)": "Khoảng cách mép ảnh (px)",
  "Boxes this close to the image border must be marked truncated.": "Box sát mép ảnh trong khoảng này phải gắn truncated.",
  "Detector confidence floor": "Ngưỡng tin cậy model",
  "0.68 keeps the tuned per-class floors; lower = more alerts.": "0.68 giữ ngưỡng đã tinh chỉnh theo lớp; thấp hơn = báo nhiều hơn.",
  "Night confidence shift": "Cộng ngưỡng ban đêm",
  "Extra confidence required at night.": "Độ tin cậy cộng thêm khi ảnh ban đêm.",
  "Rain confidence shift": "Cộng ngưỡng trời mưa",
  "Extra confidence required in rain.": "Độ tin cậy cộng thêm khi trời mưa.",
  "Live detector scored {n} new images ({s} s/img).": "Model đã chấm {n} ảnh mới ({s} giây/ảnh).",
  "{n} frames had no image file: geometry checks only.": "{n} ảnh không có file ảnh: chỉ chạy luật hình học.",
  "Reading annotations...": "Đang đọc nhãn...",
  "Running detector on new images {d}/{n}": "Đang chạy model trên ảnh mới {d}/{n}",
  "Scoring with 12 detectors and meta-ranker...": "Đang chấm bằng 12 bộ bắt lỗi và meta-ranker...",
  "New images without cached predictions are scored live on CPU by {model}{tta}.":
    "Ảnh mới chưa có dự đoán sẽ được chấm trực tiếp trên CPU bằng {model}{tta}.",
  "Max {n} new images per batch.": "Tối đa {n} ảnh mới mỗi lô.",
  "Live detector unavailable: only images with cached predictions get model-based checks.":
    "Chưa có model chạy trực tiếp: chỉ ảnh đã có dự đoán sẵn mới được kiểm bằng model.",
  "Uploaded & scored {name} ({n} frames)": "Đã tải lên và chấm {name} ({n} ảnh)",
  "Upload error: {err}": "Lỗi tải lên: {err}",
  "Testing CVAT API connection...": "Đang kiểm tra kết nối API CVAT...",
  "Connected to {url} — found {n} accessible tasks.": "Đã kết nối {url} — tìm thấy {n} task truy cập được.",
  "Connection error: {err}": "Lỗi kết nối: {err}",
  "Pulling frames & shapes from Task #{task} / Job #{job}...": "Đang kéo ảnh và box từ Task #{task} / Job #{job}...",
  "Pulled {n} frames into SpotlightQC.": "Đã kéo {n} ảnh vào SpotlightQC.",
  "Synced CVAT Task #{task} / Job #{job} ({n} frames)": "Đã đồng bộ CVAT Task #{task} / Job #{job} ({n} ảnh)",
  "Pull error: {err}": "Lỗi khi kéo: {err}",
  "Pushing anchored defect Issue pins to CVAT Job #{job}...": "Đang đẩy ghim lỗi lên CVAT Job #{job}...",
  "Created {n} CVAT Issue pins ({d} duplicates skipped).": "Đã tạo {n} ghim lỗi trên CVAT (bỏ qua {d} ghim trùng).",
  "Push error: {err}": "Lỗi khi đẩy: {err}",
  "Upload Real Annotation Batch (CVAT XML / BDD100K JSON / YOLO ZIP)": "Tải lô nhãn thật (CVAT XML / BDD100K JSON / YOLO ZIP)",
  "Drop any real export from CVAT or team members to audit with all 12 defect detectors and edit in-app.":
    "Chọn file xuất từ CVAT hoặc của thành viên để kiểm tra bằng cả 12 bộ bắt lỗi và sửa ngay trong app.",
  "Scoring batch...": "Đang chấm lô dữ liệu...",
  "Click to select .xml, .json, or .zip archive": "Bấm để chọn file .xml, .json hoặc .zip",
  "Supports CVAT for Images 1.1 (.xml), BDD100K (.json), or .zip (images/ + labels/)":
    "Hỗ trợ CVAT for Images 1.1 (.xml), BDD100K (.json) hoặc .zip (images/ + labels/)",
  "Live CVAT Server Bridge (app.cvat.ai / Local CVAT)": "Kết nối trực tiếp máy chủ CVAT (app.cvat.ai / CVAT cục bộ)",
  "Pull live Job frames & annotations into SpotlightQC or push defect pins directly onto CVAT frames.":
    "Kéo ảnh và nhãn của Job vào SpotlightQC hoặc đẩy ghim lỗi thẳng lên ảnh trên CVAT.",
  "CVAT Base URL": "Địa chỉ CVAT",
  "Personal Access Token": "Token truy cập cá nhân",
  "Or Username": "Hoặc tên đăng nhập",
  Password: "Mật khẩu",
  "Min Push Risk": "Rủi ro tối thiểu để đẩy",
  "Test Connection": "Kiểm tra kết nối",
  "Pull CVAT Job": "Kéo Job CVAT",
  "Push Slice Issues to CVAT": "Đẩy lỗi của lát cắt lên CVAT",

  // Triage workstation
  "Saved {id}: Risk {a} -> {b} ({ms}ms)": "Đã lưu {id}: Rủi ro {a} -> {b} ({ms}ms)",
  "Save failed: {err}": "Lưu thất bại: {err}",
  "Smart Fix on F#{f}: Score {a} -> {b} ({ms}ms)": "Sửa nhanh F#{f}: Điểm {a} -> {b} ({ms}ms)",
  "Smart Fix failed: {err}": "Sửa nhanh thất bại: {err}",
  "Reset {id} back to original labels": "Đã khôi phục {id} về nhãn gốc",
  "Suppressed false-alarm pattern '{p}' across queue": "Đã tắt mẫu báo giả '{p}' trên toàn hàng đợi",
  "Active Learning vote '{v}' applied to {id}": "Đã áp dụng phiếu Active Learning '{v}' cho {id}",
  "Prioritized Queue [J/K]": "Hàng đợi ưu tiên [J/K]",
  "{n} frames": "{n} ảnh",
  "No frames match current filter slice.": "Không có ảnh nào trong lát cắt đang lọc.",
  "{b}b · {e} err": "{b} box · {e} lỗi",
  "Select a frame from the Triage Queue to inspect and edit bounding boxes.":
    "Chọn một ảnh trong hàng đợi để xem và sửa bounding box.",

  // Defect panel
  "Open CVAT": "Mở CVAT",
  "Zero Defect Signals Remaining": "Không còn tín hiệu lỗi",
  "All 12 defect detectors passed on this frame.": "Ảnh này đã qua cả 12 bộ bắt lỗi.",
  "Suppress false-alarm pattern '{p}' across batch": "Tắt mẫu báo giả '{p}' trên toàn lô",
  "Mute Pattern": "Tắt mẫu",
  "Apply All Smart Fixes ({n})": "Áp dụng mọi bản sửa nhanh ({n})",
  "Online Active Learning: Boost similar defect patterns across queue":
    "Active Learning: tăng ưu tiên các mẫu lỗi tương tự trong hàng đợi",
  "Confirm Defect": "Xác nhận lỗi",
  "Online Active Learning: Mark clean / down-weight false alarm":
    "Active Learning: đánh dấu sạch / giảm trọng số báo giả",
  "Mark Clean Pass": "Đánh dấu ảnh sạch",

  // Box editor
  "Select / Edit": "Chọn / Sửa",
  "Draw [N]": "Vẽ [N]",
  "Undo [Ctrl+Z]": "Hoàn tác [Ctrl+Z]",
  Undo: "Hoàn tác",
  "Zoom in": "Phóng to",
  "Zoom out": "Thu nhỏ",
  "Reset zoom": "Đặt lại thu phóng",
  "All ({n})": "Tất cả ({n})",
  "Overlay 5-View Ensemble & SAHI predictions [M]": "Hiện dự đoán Ensemble 5 góc nhìn & SAHI [M]",
  "Ensemble [M]": "Ensemble [M]",
  "Restore original dataset labels": "Khôi phục nhãn gốc của bộ dữ liệu",
  "Scoring...": "Đang chấm...",
  "Save & Re-Score*": "Lưu & Chấm lại*",
  "Re-Score": "Chấm lại",
  "Box:": "Box:",
  "None (click box)": "Chưa chọn (bấm vào box)",
  "{w}x{h} · Wheel Zoom · Space+Drag Pan": "{w}x{h} · Lăn chuột để zoom · Space+Kéo để di chuyển",
  "Delete selected box [Del]": "Xóa box đang chọn [Del]",
  Delete: "Xóa",
  ADD: "THÊM",
  RESTORE: "KHÔI PHỤC",

  // Zoom comparison
  "Defect Evidence · Zoom Comparison": "Bằng chứng lỗi · So sánh phóng to",
  "{n} findings": "{n} phát hiện",
  "AI consensus": "AI đồng thuận",
  "Missing / edge": "Thiếu / chạm mép",
  Neighbor: "Box lân cận",
  "Brighten dark / night crops for inspection (display only)": "Tăng sáng ảnh tối / ban đêm để soi (chỉ hiển thị)",
  Brighten: "Tăng sáng",
  "Select #{id}": "Chọn #{id}",
  "1 · Raw": "1 · Ảnh gốc",
  "2 · Annotator": "2 · Người gán",
  "3 · AI evidence": "3 · AI so sánh",
  "Zoomed crop · {w}x{h}px": "Vùng phóng to · {w}x{h}px",
  "Removed in draft": "Đã xóa trong bản nháp",
  "Box #{id} is no longer in the current draft": "Box #{id} không còn trong bản nháp hiện tại",
  "No annotator box": "Chưa có box người gán",
  "No label here — AI suspects a missing '{cls}'": "Không có nhãn — AI nghi sót '{cls}'",
  "Deleted by annotator": "Người gán đã xóa",
  "Pre-label '{cls}' was removed in the submission": "Box Pre-label '{cls}' đã bị xóa trong bản nộp",
  "Suspect region (no linked annotation)": "Vùng nghi ngờ (không gắn với box nào)",
  "No AI box to compare": "Không có box AI để đối chiếu",
  "Dashed blue: annotator · Green: AI consensus (IoU {iou})": "Xanh nét đứt: người gán · Xanh lá: AI đồng thuận (IoU {iou})",
  "No reference AI box matched": "Không khớp được box AI tham chiếu",
  "Annotator '{a}' vs AI '{b}' ({conf}%)": "Người gán '{a}' so với AI '{b}' ({conf}%)",
  "Suggested class: '{cls}'": "Lớp gợi ý: '{cls}'",
  "AI detects '{cls}' ({conf}%, {votes} votes)": "AI phát hiện '{cls}' ({conf}%, {votes} phiếu)",
  "Pre-label box '{cls}' was deleted": "Box Pre-label '{cls}' đã bị xóa",
  "AI detects '{cls}'": "AI phát hiện '{cls}'",
  "near border": "gần mép",
  left: "trái",
  right: "phải",
  top: "trên",
  bottom: "dưới",
  "Touches image edge ({edges})": "Chạm mép ảnh ({edges})",
  "Red bar: image border touched ({edges}) but truncated = false": "Vạch đỏ: chạm mép ảnh ({edges}) nhưng truncated = false",
  "Box #{id} overlaps {others} on the same object (IoU {iou})": "Box #{id} trùng {others} trên cùng một vật thể (IoU {iou})",
  "Duplicate geometry rule flagged this box": "Luật box trùng đã đánh dấu box này",
  "Dashed amber: {n} box(es) overlapping this object, occluded = false": "Vàng nét đứt: {n} box chồng lên vật thể này, occluded = false",
  "AI {cls} ({conf}%)": "AI {cls} ({conf}%)",
  "Geometry rule flagged this box": "Luật hình học đã đánh dấu box này",
  "AI {cls} ({conf}%) for reference": "AI {cls} ({conf}%) để tham khảo",
  "Rule-based signal ({code})": "Tín hiệu theo luật ({code})",
};

/** Fallback English text per issue type, used only when the backend sent no message_en. */
const REASON_EN: Record<string, string> = {
  MISSING_OBJECT: "Possible missing '{cls}': the AI consensus sees an unlabeled object here",
  CLASS_CONFUSION: "Box #{id} may have the wrong class: AI suggests '{cls}'",
  SUSPECT_RECLASSIFY: "Box #{id} was relabeled away from the pre-label class: AI suggests '{cls}'",
  BOUNDARY_MISMATCH: "Box #{id} ('{cls}') is loose, tight or shifted versus the AI consensus box",
  GHOST_BOX: "Box #{id} ('{cls}') has no supporting detection: possible ghost box",
  DUPLICATE_BOX: "Box #{id} ('{cls}') duplicates another box on the same object",
  OCCLUSION_CONFLICT: "Box #{id} ('{cls}') is covered by foreground objects but occluded = false",
  TRUNCATION_CONFLICT: "Box #{id} ('{cls}') touches the image border but truncated = false",
  TINY_OR_INVALID_BOX: "Box #{id} ('{cls}') is degenerate (< 4px) or outside the image",
  PERSPECTIVE_OUTLIER: "Box #{id} ('{cls}') has an implausible size or aspect for the dashcam perspective",
  RUSHED_ANNOTATION: "This frame was annotated unusually fast: review the whole frame",
  ACCIDENTAL_DELETION: "A confident pre-label '{cls}' box was deleted by the annotator",
  RUBBER_STAMP_SUBMISSION: "Busy scene submitted with almost no edits to the pre-labels",
};

export function interpolate(template: string, vars?: Record<string, string | number>): string {
  if (!vars) return template;
  return template.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
}

export interface I18nValue {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: TFn;
}

export const I18nContext = createContext<I18nValue | null>(null);

export function useI18n(): I18nValue {
  const ctx = useContext(I18nContext);
  if (!ctx) throw new Error("useI18n must be used inside <I18nProvider>");
  return ctx;
}

/** Localized text for one detector finding. */
export function reasonText(
  lang: Lang,
  r: { issue_type: string; message_vi: string; message_en?: string; annotation_id?: number | null; target_class?: string }
): string {
  if (lang === "vi") return r.message_vi;
  if (r.message_en) return r.message_en;
  const tpl = REASON_EN[r.issue_type];
  if (!tpl) return r.message_vi;
  return interpolate(tpl, { id: r.annotation_id ?? "?", cls: r.target_class || "object" });
}

/** Localized 1-click Smart Fix button label (built from the action, not the backend string). */
export function smartFixLabel(t: TFn, issueType: string, sf: SmartFixDescriptor): string {
  const cls = sf.target_class || "object";
  const id = sf.annotation_id ?? "?";
  switch (sf.action) {
    case "relabel":
      return t("Relabel → {cls}", { cls });
    case "add_box":
      return issueType === "ACCIDENTAL_DELETION" ? t("+ Restore '{cls}'", { cls }) : t("+ Add missing '{cls}'", { cls });
    case "delete_box":
      return t("Delete box #{id}", { id });
    case "set_occluded":
      return t("Set occluded = true");
    case "set_truncated":
      return t("Set truncated = true");
    case "snap_bbox":
      return t("Snap box #{id} to contour", { id });
    case "verify_frame":
      return t("Mark frame verified");
    default:
      return sf.label;
  }
}
