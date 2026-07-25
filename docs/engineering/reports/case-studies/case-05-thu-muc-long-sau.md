[← Về index](index.md)

# Case 5: Mỗi folder chứa nhiều thư mục con (cấu trúc lồng sâu)

**Vấn đề:** nếu mỗi phòng ban tự phát sinh thư mục con (vd `hr/policies/2026/`, `hr/policies/archive/`), logic path-based metadata ở [case 02](case-02-thieu-metadata.md)/[case 03](case-03-sai-thu-muc.md) dễ vỡ nếu code giả định path chỉ có đúng 1 cấp cố định.

**Phương án phổ biến nhất:**

1. **Recursive loader** (vd `DirectoryLoader` với glob đệ quy) thay vì loader chỉ đọc 1 cấp — bắt hết file ở mọi độ sâu, không âm thầm bỏ sót thư mục con.
2. **Tách field path** — `department` = segment cố định (segment đầu sau root), phần path còn lại lưu thành metadata phụ (`subpath`/`category`) thay vì ép toàn bộ path vào 1 field duy nhất.
3. **Naming convention cho thư mục đặc biệt** (`archive/`, `draft/`) để loại trừ khỏi ingest chính nếu cần — quy ước, không cần code phức tạp.

**Áp dụng cho project này:** dùng loader recursive ngay từ đầu (glob `**/*`), tách `department` (segment đầu) khỏi phần path chi tiết hơn trong metadata — tránh phải sửa lại pipeline khi cấu trúc thư mục lồng sâu hơn về sau.

**Nguồn:**
- [Support one-click indexing of multiple folders and nested directories — AnythingLLM issue](https://github.com/Mintplex-Labs/anything-llm/issues/5000)
- [Data Ingestion for RAG: An IBM Cookbook Guide](https://www.ibm.com/think/architectures/rag-cookbook/data-ingestion)

## Đã implement thật (2026-07-23) — dùng chung `app/metadata_schema.py` với [case 02](case-02-thieu-metadata.md)

`split_department_and_subpath(rel_path)`: `department` = **chỉ segment đầu tiên** sau root (vd `hr`), `subpath` = phần còn lại **nguyên vẹn dù dài bao nhiêu cấp** (vd `policies/2026/chinh-sach.md`) — không cố parse tiếp các cấp sau, tránh code vỡ khi cấu trúc thư mục đổi sâu hơn.

Bước 1 (recursive loader) xác nhận đã có sẵn từ trước (`os.walk` đệ quy mọi cấp trong `app/ingest.py`). Bước 3 (naming convention loại trừ `archive/`/`draft/`) — chưa cần, chưa có nhu cầu thực tế.

**Test:** `tests/test_metadata_schema.py::test_split_department_and_subpath_nested_multiple_levels` + 1 test tích hợp trong `test_ingest.py` (ingest thật 1 file trong `hr/policies/2026/`, xác nhận `department="hr"`, `subpath="policies/2026/chinh-sach.md"` — không vỡ dù lồng 3 cấp).

**Trạng thái:** **đã implement + test pass thật** (bước 1+2).

---
[← Về index](index.md)
