[← Về index](index.md)

# Case 10: Tên file đúng nhưng nội dung bên trong khác hoàn toàn

**Vấn đề:** filename/title gợi ý 1 chủ đề nhưng nội dung thực tế là thứ khác (lỗi save nhầm, copy nhầm, hoặc cố ý cấy lỗi test) — nếu hệ thống tin filename để gán metadata/route ([case 02](case-02-thieu-metadata.md)/[case 03](case-03-sai-thu-muc.md)), toàn bộ chuỗi xử lý sau đó đều sai theo mà không ai biết. Đây là case khó phát hiện tự động nhất trong 10 case gốc — "không có tín hiệu lỗi nào" đúng như risk-assessment gốc từng nhận định.

**Phương án phổ biến nhất:**

1. **Content-derived title/summary đối chiếu với filename** — sinh tóm tắt/chủ đề từ nội dung thực tế (LLM nhẹ hoặc classifier), so với tên file/tiêu đề khai báo; lệch nhiều thì flag review thay vì tin tên file.
2. **Version/hash tracking theo path** — lưu hash nội dung theo từng file path qua các lần ingest; cùng path nhưng hash đổi đột ngột và nội dung mới không liên quan chủ đề cũ (embedding similarity thấp bất thường so với version trước) → cảnh báo "nội dung bị thay bất thường dưới cùng tên file".
3. **File signature/magic-byte check** — lớp rẻ nhất, chỉ bắt được trường hợp cực đoan (đổi hẳn định dạng file, vd `.docx` thật ra là `.pdf` đổi đuôi), không bắt được mismatch về nội dung/chủ đề.

**Áp dụng cho project này:** ưu tiên bước 1 (content vs filename check) làm cơ chế chính, tận dụng luôn bước classify nội dung đã dựng ở [case 03](case-03-sai-thu-muc.md) (mở rộng thêm so sánh title). Bước 2 (version/hash) dùng chung hạ tầng với ingestion log ở [case 07](case-07-tai-lieu-thieu-sai-loi.md) — và thực ra, manifest hash SHA-256 của incremental ingest ([case 04](case-04-volume-lon.md), đã implement) đã lưu sẵn hash theo từng path, là nửa đầu của bước 2 (phát hiện "hash đổi"); phần còn thiếu là so sánh embedding similarity giữa version cũ/mới để biết "đổi nội dung có hợp lý không" hay "đổi bất thường". Đây cũng là case phù hợp nhất để đưa vào `known_issues.json` làm test oracle (theo kế hoạch ở [case 00](case-00-mo-rong-du-lieu-test.md)), vì rất khó verify bằng mắt thường khi số lượng file tăng lên.

**Nguồn:**
- [Detection of mismatch between book content and description — US Patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9262465)
- [File Signature Checker — Magic Bytes Detector](https://monocalc.com/tool/encode_decode/file_signature_checker)

## Đã implement thật (2026-07-23, scope rút gọn) — `app/title_mismatch.py`

**Vì sao KHÔNG chỉ tái dùng `dept_classifier` của [case 03](case-03-sai-thu-muc.md):** case 03 chỉ phân loại ở mức 4 department lớn (hr/finance/legal/engineering) — không bắt được trường hợp thực tế nhất của case 10: file **đúng department, sai TOPIC con** (vd file tên "chính-sách-nghỉ-phép.md" nhưng nội dung thật ra là đánh giá hiệu suất — cả 2 đều "hr", case 03 sẽ không thấy gì bất thường). Case 10 cần 1 tín hiệu khác: so **tiêu đề của chính file đó** với **thân bài của chính file đó**, không liên quan gì đến department.

**Cơ chế:** `extract_title(text)` lấy dòng H1 đầu tiên. `check_title_content_mismatch(rel_path, text)` tách từ khoá có nghĩa trong tiêu đề (bỏ stopword tiếng Việt phổ biến + tên công ty lặp lại ở hầu hết tiêu đề như "Công ty TNHH ... ABC" — nếu không bỏ, cụm này sẽ áp đảo tỷ lệ overlap một cách giả tạo), tính tỷ lệ bao nhiêu % từ khoá đó xuất hiện trong thân bài (phần text sau dòng tiêu đề, tránh so 1 đoạn với chính nó). Tỷ lệ dưới ngưỡng 0.34 → flag. Tiêu đề quá ít từ khoá có nghĩa (< 2) → không đủ để kết luận, không flag.

**Verify trên corpus thật trước khi chốt ngưỡng:** chạy thử trên cả 6 file `data/raw/*/*.md` — **0 false positive**. Một lần thử ban đầu ghép tiêu đề "Chính sách Lương" với thân bài `checklist-onboarding.md` để làm ví dụ "mismatch" nhưng **không bị flag** — vì `checklist-onboarding.md` thật ra có nhắc tới cụm "chính sách lương" (tham chiếu chéo hợp lệ trong tài liệu thật), không phải bug mà là hành vi đúng. Đổi sang ghép với thân bài `code-review-guidelines-vi.md` (chủ đề hoàn toàn khác, 0 từ vựng chung) mới tạo được ví dụ mismatch thật sự (overlap 0.333, dưới ngưỡng).

**`append_title_mismatch_flags`:** dùng lại đúng pattern "flag + note theo hash" như case 03/08/11.

**Đã wire vào `app/ingest.py::ingest()` mặc định**, song song với dept-mismatch check của case 03, cũng soft gate (không chặn ingest). Report thêm field `title_mismatches_flagged`.

**Fixture + test:** `tests/fixtures/case10_title_mismatch/` (1 file tiêu đề nói nghỉ phép nhưng thân bài là code review, 1 file đúng làm negative control) + `known_issues.json`. `tests/test_title_mismatch.py` (8 test, gồm cả kiểm tra 0 false positive trên corpus thật) + 1 test tích hợp trong `tests/test_ingest.py` — tất cả pass.

**Giới hạn quan trọng cần biết:** đây là keyword overlap **thuần bề mặt** — chỉ bắt được khi tiêu đề và nội dung dùng từ vựng khác nhau rõ rệt (sai hẳn chủ đề). **Không bắt được diễn đạt lại bằng từ đồng nghĩa** (vd tiêu đề "nghỉ phép" nhưng thân bài toàn dùng "ngày phép năm" mà không có từ "nghỉ phép" nguyên văn) — muốn bắt mức độ này cần embedding/LLM, ngoài phạm vi quyết định chi phí đã chốt ở [case 06](case-06-dinh-dang-kem-cho-llm.md)/[case 11](case-11-content-conflict-detection.md), nên **chủ động không làm**, không phải thiếu sót quên làm.

**Trạng thái:** **đã implement + test pass thật** (bước 1, scope rút gọn xuống mức keyword overlap thay vì content-classification đầy đủ như dự tính ban đầu). Bước 2 (version/hash + embedding similarity giữa các version) **chưa implement**.

---
[← Về index](index.md)
