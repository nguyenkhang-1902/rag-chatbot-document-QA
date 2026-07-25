[← Về index](index.md)

# Case 7: Tài liệu thiếu / sai / lỗi

**Vấn đề:** tài liệu chưa từng được ingest (thiếu hoàn toàn), hoặc file lỗi/corrupt khiến ingest fail âm thầm — hệ thống không tự biết, chỉ phát hiện qua review thủ công.

**Phương án phổ biến nhất:**

1. **Ingestion log bắt buộc** — mọi lần chạy ingest ghi lại danh sách file thành công/thất bại/skip kèm lý do (corrupt, unsupported format, parse error), không để lỗi biến mất im lặng.
2. **Coverage check** — so khớp danh sách file thực tế trên đĩa với danh sách đã ingest (theo path/hash); báo diff = file thiếu hoặc file mới chưa ingest.
3. **Schema/format validation trước ingest** — reject file rỗng hoặc corrupt (mismatch giữa magic bytes và extension), log lại thay vì làm dừng cả pipeline.
4. **Sampling review định kỳ** để bắt lỗi nội dung sai mà validation tự động không thấy (sai business logic, không phải lỗi kỹ thuật).

**Áp dụng cho project này:** ưu tiên bước 1+2 (ingestion log + coverage diff) — rẻ nhất, giải quyết trực tiếp đúng vấn đề "không tự biết thiếu". Bước 3 tận dụng luôn cơ chế parser từ [case 06](case-06-dinh-dang-kem-cho-llm.md). Bước 4 để dành khi có bộ câu hỏi eval ổn định hơn.

**Nguồn:**
- [RAG Checklist: 12 Pre-Production Checks — Altersquare](https://altersquare.io/rag-implementation-checklist-validate-enterprise-documents/)
- [RAG Data Ingestion: Enterprise Implementation — Informatica](https://www.informatica.com/resources/articles/enterprise-rag-data-ingestion.html)

## Đã implement thật (2026-07-23) — `app/ingestion_log.py`

**Bước 1 (ingestion log bắt buộc):** mỗi lần chạy `ingest()` ghi 1 dòng JSON (JSONL, `.ingestion_log.jsonl`, **chỉ append không ghi đè**) — kèm timestamp, toàn bộ report, và danh sách `failures` (file nào lỗi parse + lý do).

**Bước 2 (coverage check):** `check_coverage(root_dir, manifest, loader_registry)` so **toàn bộ file thực tế trên đĩa** (kể cả định dạng KHÔNG hỗ trợ) với manifest — trả về 3 nhóm: `covered` (đã ingest), `unsupported_format` (định dạng không có loader — trước đây bị bỏ qua âm thầm, giờ được liệt kê rõ), `not_yet_ingested` (định dạng hỗ trợ nhưng chưa/không ingest được — vd do lỗi parse lần trước).

**Phát hiện quan trọng khi implement — robustness thật, không chỉ log:** trước đây nếu 1 file `.docx`/`.pdf` bị corrupt, `loader_fn(file_path)` ném exception sẽ làm **crash toàn bộ `ingest()`**, không file nào trong đợt đó được ingest — đúng vấn đề cốt lõi case 07 mô tả ("fail âm thầm... không tự biết"), thực ra tệ hơn: fail ồn ào nhưng làm hỏng lây các file tốt khác. Sửa bằng cách bọc từng file trong try/except riêng biệt trong `app/ingest.py` — file lỗi được ghi vào `failures`, **không đánh dấu vào manifest** (để lần ingest sau tự động thử lại), các file còn lại trong cùng đợt vẫn ingest bình thường.

**Đã wire vào `ingest()` mặc định.** Report thêm field `files_failed`, `unsupported_format_files`.

**Test (`tests/test_ingestion_log.py`, 4 test) + 3 test tích hợp trong `test_ingest.py`** (file `.docx` giả không phải zip hợp lệ → ingest vẫn thành công cho file còn lại, file lỗi không vào manifest; ghi log đúng mỗi lần chạy; phát hiện đúng file định dạng không hỗ trợ) — pass hết.

**Bước 3 (schema/format validation trước ingest)** tận dụng một phần qua chính cơ chế try/except trên. **Bước 4 (sampling review định kỳ)** — chưa implement, để dành khi có bộ câu hỏi eval ổn định hơn (đúng như đánh giá ban đầu).

**Trạng thái:** **đã implement + test pass thật** (bước 1+2, một phần bước 3).

---
[← Về index](index.md)
