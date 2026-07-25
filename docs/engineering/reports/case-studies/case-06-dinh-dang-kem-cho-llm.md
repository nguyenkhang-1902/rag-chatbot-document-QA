[← Về index](index.md)

# Case 6: Tài liệu chưa định dạng tốt để LLM đọc/trích xuất

**Vấn đề:** PDF nhiều cột/bảng, scan ảnh, format lộn xộn → extract sai thứ tự/dính chữ/thiếu nội dung, **không có tín hiệu báo lỗi nào**.

**Phương án phổ biến nhất (rẻ → tốn hơn):**

1. **Parser layout-aware theo loại file** — phân biệt block loại gì (text/table/heading) thay vì đọc raw text tuần tự; bảng nên xuất thành cấu trúc (markdown table/CSV) thay vì text phẳng.
2. **Render-mode detection** (native/scanned/mixed) — chỉ chạy OCR khi thật sự cần, tránh tốn chi phí cho file vốn đã là text thật.
3. **OCR quality scoring** — gắn confidence cho từng trang/chunk OCR, hạ trọng số hoặc flag review cho phần confidence thấp thay vì tin tuyệt đối.
4. **Benchmark riêng** cho tài liệu phức tạp (multi-column, table-heavy) để biết parser có lỗi hệ thống ở dạng nào.

**Áp dụng cho project này (đánh giá ban đầu):** corpus lúc đó toàn văn bản tự viết, chưa có PDF scan — bước 1 được coi là đủ.

**Nguồn:**
- [OCR Hinders RAG: Evaluating the Cascading Impact of OCR on RAG](https://arxiv.org/pdf/2412.02592)
- [Best PDF Parser for RAG Apps — Nanonets](https://nanonets.com/blog/best-pdf-parser-for-rag-apps-a-comprehensive-guide/)
- [Parsing Complex PDF Tables for RAG with Azure AI Document Intelligence](https://explore.n1n.ai/blog/parsing-complex-pdf-tables-rag-azure-document-intelligence-2026-06-13)

## Refinement (2026-07-23) — phương án ban đầu cho 4 loại tài liệu test (PDF nhiều cột, scan ảnh, format lộn xộn, vô nghĩa)

| Loại | Vấn đề | Xử lý dự kiến ban đầu |
|---|---|---|
| PDF nhiều cột | Loader mặc định (PyPDFLoader) đọc text theo thứ tự ký tự trên trang, dễ trộn 2 cột thành 1 dòng vô nghĩa | Dùng parser layout-aware, so sánh output trên chính file test để xác nhận |
| Scan ảnh | Không có text layer → loader text trả về rỗng/lỗi | Detect "có text layer hay không" trước khi chọn pipeline; nếu không có → route qua OCR riêng |
| Format lộn xộn | Whitespace/encoding lỗi, ký tự rác | Rule-based cleaning đã chốt ở [case 01](case-01-du-lieu-rac.md) |
| "Vô nghĩa" (nội dung logic rỗng, vd lorem ipsum/text ngẫu nhiên) | Không phải lỗi format — không có tín hiệu kỹ thuật nào báo lỗi | LLM-as-judge chạy 1 câu hỏi nhị phân "đoạn text này có mạch lạc/có nghĩa không?" |

Tất cả 4 loại dự kiến đi qua chung pipeline: detect trước khi chọn loader → extract bằng parser đúng loại → 2 lớp check (rule-based cleaning + coherence check) → gắn quality flag vào metadata → **không tự động xoá file**, chỉ đánh dấu để review, dùng chung cơ chế "flag + note" đã nêu ở refinement [case 03](case-03-sai-thu-muc.md).

## Thu hẹp phạm vi (2026-07-23, sau khi review kết quả test oracle)

Quyết định **bỏ hẳn 2/4 loại — "format lộn xộn" và "nội dung vô nghĩa"** khỏi pipeline tự động. Lý do (theo yêu cầu trực tiếp): "nội dung vô nghĩa" là việc cần người thật kiểm chứng — không có ranh giới rule-based rõ ràng, và giao cho LLM-as-judge chấm từng file bị đánh giá là **chi phí không đáng so với lợi ích** ở quy mô nhỏ này (dù về tiền là 0đ vì chạy Ollama local, chi phí thực là thời gian + độ tin cậy của 1 phán đoán chủ quan không kiểm chứng lại được). "Format lộn xộn" gộp chung vào quyết định này vì thuộc cùng nhóm "rẻ nhưng giá trị thấp, ưu tiên sau". Case 6 từ nay **chỉ còn 2 trọng tâm: PDF nhiều cột và PDF scan ảnh** — 2 loại có tín hiệu kỹ thuật rõ ràng (đo được bằng ground truth, không cần phán đoán chủ quan).

## Đã implement thật (không chỉ detect, mà đọc đúng luôn) — `app/pdf_loader.py`

Thay thế hoàn toàn `PyPDFLoader` trong `app/ingest.py`. Dùng `pdfplumber` (đã đủ dùng cho cả trích xuất text có toạ độ lẫn render ảnh trang để OCR — không cần thêm PyMuPDF/poppler):

- **PDF nhiều cột:** detect qua khoảng trống trong phân bố toạ độ x của từ trên trang — điểm mấu chốt (rút ra từ thực nghiệm): **không dùng % chiều rộng trang** để đặt ngưỡng (gutter cột thật ~20-45pt trên trang A4 rộng ~595pt, chỉ ~4-8%, thấp hơn cả ngưỡng "an toàn" ban đầu là 10%) — thay vào đó so khoảng trống lớn nhất với khoảng trống lớn **thứ nhì** (phải nổi bật ≥2.5 lần), kết hợp ngưỡng tuyệt đối tối thiểu 20pt. Khi phát hiện, đọc riêng từng cột theo đúng thứ tự rồi nối lại.
- **PDF scan ảnh:** detect qua số từ trích xuất được quá thấp (< 5 từ/trang) → fallback OCR bằng `pytesseract` trên ảnh render của trang (qua `page.to_image()` của `pdfplumber`, không cần binary Poppler).
- **Kết quả đo thực tế** (`tests/test_pdf_loader.py`, chạy pass): multi-column similarity **0.999** (so với 0.261 nếu vẫn dùng PyPDFLoader mặc định), scanned OCR similarity **0.992**, và xác nhận PDF 1 cột bình thường **không bị flag nhầm** thành nhiều cột (test regression riêng).
- Dependency mới trong `requirements/base.txt`: `pdfplumber`, `pytesseract` (đã bỏ `pypdf` vì không còn dùng trực tiếp) — **cần cài thêm binary hệ thống `tesseract`** (không cài qua pip được), xem comment trong `requirements/base.txt`.
- Fixture test + `known_issues.json` tại `tests/fixtures/case6/`. Script sinh lại: `scripts/quality_fixtures/generate_case6_fixtures.py`.

**Trạng thái:** 2 loại còn lại (multi-column, scan ảnh) — **đã implement + test pass thật**, không chỉ dừng ở "thống nhất hướng". 2 loại đã bỏ (format lộn xộn, nội dung vô nghĩa) — **không triển khai**, để dành xử lý thủ công/người review nếu phát sinh.

---
[← Về index](index.md)
