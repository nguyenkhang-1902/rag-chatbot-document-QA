[← Về index](index.md)

# Case 3: Dữ liệu đặt sai thư mục

**Vấn đề:** file bị đặt nhầm phòng ban (vd tài liệu legal nằm trong folder `hr/`). Vì [case 02](case-02-thieu-metadata.md) suy metadata `department` từ path, lỗi này lan thẳng vào metadata sai, khiến filter theo phòng ban trả nhầm nguồn mà không có cảnh báo nào.

**Phương án phổ biến nhất:**

1. **Validate nội dung khớp path tại ingest** — dùng classifier nhẹ hoặc LLM đoán chủ đề/phòng ban thực tế từ nội dung, so với `department` suy từ path; lệch thì flag warning thay vì tin path tuyệt đối.
2. **Content-based routing thay vì path-based thuần** — coi path chỉ là gợi ý mặc định, `department` chính thức được xác nhận qua bước classify nội dung.
3. **Review thủ công các file bị flag mismatch** trước khi ingest chính thức — phù hợp khi quy mô còn nhỏ, chưa cần tự động re-route.

**Áp dụng cho project này:** corpus nhỏ, tự tạo — mismatch giữa path và nội dung nhiều khả năng là lỗi cố ý cấy vào để test (theo kế hoạch `known_issues.json` ở [case 00](case-00-mo-rong-du-lieu-test.md)). Ưu tiên xây bước 1 (validate + flag) làm cơ chế phát hiện chính, chưa cần bước 2 (tự động re-route).

**Nguồn:**
- [RAGRouter: Learning to Route Queries to Multiple Retrieval-Augmented Language Models](https://arxiv.org/pdf/2505.23052)
- [Guide to RAG for Document AI — Docsumo](https://www.docsumo.com/blog/rag-for-document-ai)

## Refinement (2026-07-23) — cơ chế cảnh báo + lưu note khi phát hiện lệch

Bổ sung cụ thể cho phương án 1: **soft gate, không chặn cứng**. Khi ingest, sau bước classify nội dung, so `department` suy từ nội dung với `department` suy từ path — lệch thì in cảnh báo rõ ràng (file nào, path nói gì, nội dung có vẻ là gì, confidence bao nhiêu), nhưng không tự block. Người dùng chọn: sửa lại thư mục, hoặc xác nhận giữ nguyên (có thể là file liên phòng ban hợp lệ).

Nếu chọn giữ nguyên: **bắt buộc ghi lại quyết định**, không chỉ cảnh báo rồi mất. Lưu vào 1 file nhẹ `flagged_files.json` (đường dẫn, hash nội dung tại thời điểm review, lý do flag, ai/khi nào duyệt). Lần ingest sau, nếu hash không đổi → không cảnh báo lại (tránh "warning fatigue"). Nếu hash đổi → cảnh báo lại từ đầu, không tự kế thừa quyết định cũ.

Cơ chế "flag + note theo hash" này là hạ tầng dùng chung, không riêng case 3 — tái sử dụng cho [case 06](case-06-dinh-dang-kem-cho-llm.md) (định dạng kém/vô nghĩa), [case 07](case-07-tai-lieu-thieu-sai-loi.md) (file lỗi), [case 10](case-10-filename-content-khong-khop.md) (filename/content mismatch). Nên xây 1 lần.

## Đã implement thật (2026-07-23) — `app/dept_classifier.py` + `app/dir_mismatch.py`

**Classifier department từ nội dung — thuần keyword, KHÔNG dùng LLM/embedding:** `app/dept_classifier.py::predicted_department(text)` đếm số lần xuất hiện của bộ từ khoá đặc trưng cho từng department (hr/finance/legal/engineering, rút ra từ chính vốn từ thật trong `data/raw/`), chọn department điểm cao nhất. Trả về `None` nếu không có tín hiệu (0 điểm mọi department) hoặc hoà điểm — **thiếu tín hiệu khác với có tín hiệu trái ngược, không nên flag khi thiếu tín hiệu**.

**Bài học thực nghiệm khi tune từ khoá:** lần đầu dùng từ khoá chủ đề luật lao động chung chung cho `hr` (vd "thử việc", "chấm dứt hợp đồng lao động", "bảo hiểm xã hội") — sai ngay trên chính file `bo-luat-lao-dong-45-2019-qh14-trich-luoc.md` (bị đoán thành `hr` thay vì `legal`, điểm hr=92 vs legal=52) vì văn bản luật gốc bàn các chủ đề này dày đặc hơn hẳn tài liệu HR nội bộ chỉ nhắc lướt qua. Sửa bằng cách đổi sang từ khoá **đặc trưng cho tiến trình nội bộ** (`onboarding`, `buddy`, `phòng nhân sự`, `phiếu lương`...) thay vì chủ đề luật lao động chung — sau khi sửa, **classifier đoán đúng 6/6 file thật trong `data/raw/`** (test bắt buộc trước khi tin dùng làm cơ chế flag, xem `tests/test_dept_classifier.py`).

**`check_department_mismatch(rel_path, text)`:** so `path_department` (thư mục cha đầu tiên trong rel_path) với `content_department`. Lệch (và content_department không phải `None`) → flag. **Soft gate đúng như đã chốt: không chặn ingest**, file vẫn được embed bình thường.

**`append_department_flags`:** dùng lại đúng pattern "flag + note theo hash, không ghi trùng khi hash không đổi, flag lại từ đầu khi hash đổi" đã áp dụng ở case 08/11.

**Đã wire vào `app/ingest.py::ingest()` mặc định** (chạy trên toàn văn từng file, trước khi split — department là thuộc tính cấp tài liệu, không phải cấp chunk). Report thêm field `dept_mismatches_flagged`.

**Fixture + test:** `tests/fixtures/case03_dir_mismatch/` (1 file legal đặt nhầm trong `hr/`, 2 file đặt đúng làm negative control) + `known_issues.json`. `tests/test_dept_classifier.py` (3 test) + `tests/test_dir_mismatch.py` (8 test) + 1 test tích hợp trong `tests/test_ingest.py` — tất cả pass.

**Giới hạn cần biết:** chỉ phân loại ở mức 4 department lớn — **không bắt được lệch topic trong cùng 1 department** (vd file "hr" nhưng sai chủ đề con so với tiêu đề, xem [case 10](case-10-filename-content-khong-khop.md) cho cơ chế bổ sung xử lý đúng trường hợp này). Từ khoá hiện tại hiệu chỉnh dựa trên đúng 6 file thật hiện có — cần bổ sung/tune lại khi corpus có thêm nhiều tài liệu đa dạng hơn.

**Trạng thái:** **đã implement + test pass thật** (cả phần refinement flag/note lẫn classifier). 

---
[← Về index](index.md)
