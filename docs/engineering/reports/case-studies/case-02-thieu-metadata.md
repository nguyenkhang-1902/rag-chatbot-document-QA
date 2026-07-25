[← Về index](index.md)

# Case 2: Quên đánh nhãn (thiếu metadata/label)

**Vấn đề:** file ingest thiếu field metadata quan trọng (nguồn, phòng ban, ngày cập nhật, version...) → gây lỗi filter/attribution, trích dẫn sai nguồn, không lọc được theo phòng ban khi trả lời.

**Phương án phổ biến nhất (rẻ → tốn hơn):**

1. **Schema bắt buộc tại ingest** — định nghĩa danh sách field bắt buộc (source, department, created_at, updated_at, version), validate ngay khi load; file thiếu field bị reject/log thay vì âm thầm ingest thiếu.
2. **Suy ra tự động từ filesystem** — phần lớn field (department = tên thư mục cha, source = đường dẫn gốc, created_at = mtime) lấy miễn phí từ cấu trúc thư mục, không cần nhập tay.
3. **Auto-tagging bằng LLM/classifier nhẹ** — chỉ dùng cho field không suy ra được từ path (topic, mức độ nhạy cảm...), cần hiểu nội dung mới gán được.
4. **Audit định kỳ + rà soát schema** cùng domain expert để field theo kịp nhu cầu thực tế, tránh schema "chết" theo thời gian.

**Áp dụng cho project này:** cấu trúc thư mục hiện tại đã theo phòng ban (hr/legal/finance/engineering) nên field `department` suy ra miễn phí từ path — chỉ cần enforce bước 1+2 (schema bắt buộc + suy từ filesystem) là đủ cho quy mô hiện tại, chưa cần bước 3-4.

**Nguồn:**
- [Metadata for RAG: Improve Contextual Retrieval — Unstructured](https://unstructured.io/insights/how-to-use-metadata-in-rag-for-better-contextual-results)
- [RAG Pipeline Security Best Practices for 2026 — Kiteworks](https://www.kiteworks.com/cybersecurity-risk-management/rag-pipeline-security-best-practices/)

## Đã implement thật (2026-07-23) — `app/metadata_schema.py`

`REQUIRED_METADATA_FIELDS = [source, department, subpath, updated_at, ingested_at]`. `build_metadata(rel_path, file_path)` suy toàn bộ field này **miễn phí từ filesystem** — không nhập tay, không cần bước 3 (auto-tagging LLM, vẫn chưa cần ở quy mô này). `updated_at` lấy từ mtime file (ISO 8601, UTC) — nền tảng trực tiếp cho [case 09](case-09-du-lieu-cu.md) (TTL/freshness) khi cần dùng tới.

`validate_metadata(metadata)` trả về danh sách field thiếu — cho phép `department=None` hợp lệ (file nằm ở root, không thuộc phòng ban nào) nhưng vẫn coi là lỗi nếu **thiếu hẳn key** department (khác với có key nhưng giá trị None).

**Đã wire vào cả `load_documents()` và `ingest()`** — mọi chunk sau ingest đều có đủ 5 field.

**Test (`tests/test_metadata_schema.py`, 8 test) + 1 test tích hợp trong `test_ingest.py`** (verify chunk thật trong Chroma có đủ metadata) — pass hết.

**Trạng thái:** **đã implement + test pass thật**.

---
[← Về index](index.md)
