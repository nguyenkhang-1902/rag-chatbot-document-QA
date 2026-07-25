[← Về index](index.md)

# Case 1: Dữ liệu rác (navigation menu, footer, cookie banner, artifact định dạng)

**Vấn đề:** tài liệu doanh nghiệp thiết kế cho người đọc, không phải cho embedding — con người tự bỏ qua header/footer/sidebar, embedding thì nhúng luôn cả rác vào vector, làm loãng ngữ cảnh thật.

**Phương án phổ biến nhất (theo thứ tự triển khai, rẻ → tốn hơn):**

1. **Parser hiểu cấu trúc tài liệu, không đọc raw text** — gần như bắt buộc, ai cũng làm. Dùng parser phân biệt được "nội dung chính" vs "nav/footer/disclaimer" (Unstructured.io, trafilatura cho web, hoặc parser riêng theo format) thay vì đọc file thành 1 chuỗi text thô.
2. **Rule-based cleaning sau khi extract** — chuẩn hoá khoảng trắng/xuống dòng, sửa lỗi encoding, và đặc biệt: phát hiện đoạn text lặp lại giống nhau ở nhiều tài liệu khác nhau từ cùng nguồn (dấu hiệu boilerplate). Rẻ, không cần model, gần như universal.
3. **Chấm điểm chất lượng bằng thống kê (quy mô lớn)** — perplexity filtering qua KenLM (model n-gram nhẹ train trên text chất lượng cao) để đánh dấu text "lạ"/nghi ngờ là rác.
4. **Classifier nhẹ hoặc LLM-as-judge** — fasttext classifier hoặc LLM chấm coherence/informativeness — bắt được rác mà rule-based bỏ lọt, tốn hơn.

**Áp dụng cho project này:** bước 1+2 là đủ, gần như miễn phí — corpus chỉ 6 tài liệu tự viết/kiểm soát được nguồn, không cần bước 3-4 (kỹ thuật cho dữ liệu web-scale).

**Nguồn:**
- [Your RAG Bot is Stupid Because Your Data is Dirty. Here is the Cleaning Pipeline.](https://medium.com/@AgenticAri/your-rag-bot-is-stupid-because-your-data-is-dirty-here-is-the-cleaning-pipeline-bd639f8a7c68)
- [Document Loading, Parsing, and Cleaning in AI](https://www.tigerdata.com/blog/document-loading-parsing-and-cleaning-in-ai-applications)
- [Rethinking KenLM: Good and Bad Model Ensembles for Efficient Text Quality Filtering](https://arxiv.org/pdf/2409.09613)
- [LLM Pre-Training Data Curation: Quality Filtering](https://callsphere.ai/blog/llm-pretraining-data-curation-quality-filtering-2026)

## Đã implement thật (2026-07-23) — `app/text_cleaner.py`

Bước 1 (parser hiểu cấu trúc) coi như đã có sẵn qua loader riêng từng định dạng. Bước 2 (rule-based cleaning) implement thật:

- `normalize_whitespace(text)`: chuẩn hoá CRLF→LF, xoá ký tự điều khiển không in được, gộp 3+ dòng trống liên tiếp thành 1 dòng cách, xoá khoảng trắng cuối dòng.
- `detect_boilerplate_lines(documents, min_doc_count=3, min_doc_fraction=0.5)`: tìm dòng văn bản **giống hệt nhau xuất hiện ở nhiều file khác nhau** trong cùng đợt ingest (dấu hiệu boilerplate thật — nav/footer/disclaimer lặp lại) — so sánh toàn corpus đang ingest, không cần khai báo trước danh sách boilerplate.
- `strip_boilerplate`/`clean_corpus`: áp dụng xoá.

**Bài học thực nghiệm khi tune:** lần đầu chạy trên corpus thật, bị **false positive** trên dòng `|---|---|` (hàng phân cách bảng markdown) — vì dòng này lặp lại y hệt ở nhiều file có bảng, bị coi nhầm là boilerplate. Sửa bằng cách loại trừ các dòng **chỉ gồm ký tự cú pháp markdown thuần** (`-`, `|`, `:`, `=`, `_`, `*`, `#`, `>`) khỏi diện ứng viên boilerplate — sau khi sửa, 0 false positive trên cả 6 file thật.

**Đã wire vào `app/ingest.py::ingest()` mặc định**, chạy trước khi split thành chunk. Report thêm field `boilerplate_lines_removed`.

**Test (`tests/test_text_cleaner.py`, 8 test, pass hết):** normalize whitespace đúng; phát hiện đúng dòng lặp lại ≥3 file; **không** flag nhầm cú pháp bảng markdown (regression test cho lỗi đã gặp); yêu cầu tối thiểu số file mới chạy detection (tránh flag nhầm trên corpus nhỏ); 0 false positive trên corpus thật. Có thêm 1 test tích hợp trong `tests/test_ingest.py`.

**Giới hạn cần biết:** chỉ bắt boilerplate **giống hệt nhau tuyệt đối** (so sánh chuỗi, không phải semantic) — không bắt được boilerplate diễn đạt hơi khác nhau giữa các file. Bước 3-4 (KenLM perplexity, LLM-as-judge coherence) vẫn **chưa implement** — như đã chốt ở [case 06](case-06-dinh-dang-kem-cho-llm.md), chi phí không đáng so với lợi ích ở quy mô này.

**Trạng thái:** **đã implement + test pass thật** (bước 1+2).

---
[← Về index](index.md)
