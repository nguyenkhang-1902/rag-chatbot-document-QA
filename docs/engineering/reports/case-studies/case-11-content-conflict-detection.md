[← Về index](index.md)

# Case 11: Content conflict detection (bổ sung 2026-07-23, không thuộc 10 case gốc)

**Vấn đề (theo yêu cầu trực tiếp, thay cho hướng "nội dung vô nghĩa" đã bỏ ở [case 06](case-06-dinh-dang-kem-cho-llm.md)):** quan tâm chính không phải "file này có vô nghĩa không" mà là **"nội dung file mới có mâu thuẫn với file cũ đã có trong hệ thống không"** — ví dụ 2 tài liệu cùng nói về 1 chính sách nhưng đưa ra số liệu khác nhau (12 ngày phép vs 20 ngày phép), cùng tồn tại trong vector store mà không ai biết, khiến RAG có thể trả lời không nhất quán tuỳ câu hỏi trúng chunk nào.

**Ràng buộc quan trọng (theo yêu cầu):** không dùng LLM để chấm — chi phí (thời gian/độ tin cậy phán đoán chủ quan) không đáng so với lợi ích, giống lý do đã bỏ "nội dung vô nghĩa" ở case 06.

## Giải pháp đã chọn và implement — cosine similarity band-pass, KHÔNG gọi LLM

Chỉ dùng lại chính embedding đã bắt buộc phải tính khi ingest (BAAI/bge-m3) — không tính thêm gì tốn kém. Với mỗi chunk mới, tìm k chunk gần nhất trong store có `source` khác (loại trừ chính file đó — bản cũ/mới của cùng 1 file đã được [incremental ingest](case-04-volume-lon.md) xử lý riêng), tính cosine similarity trực tiếp từ vector (không dùng "relevance score" nội bộ của Chroma vì cách quy đổi phụ thuộc distance metric cấu hình, dễ hiểu nhầm). Phân vùng theo similarity:

| Similarity | Ý nghĩa | Xử lý |
|---|---|---|
| > 0.97 | Gần như trùng lặp | Thuộc phạm vi [case 08](case-08-trung-lap.md) (dedup), **không** flag ở đây |
| 0.80 – 0.97 | Cùng chủ đề, khác chi tiết | **Flag nghi xung đột**, để người review |
| < 0.80 | Khác chủ đề | Bỏ qua |

Flag được ghi vào file JSON (`append_conflict_flags`), dùng chung logic "flag + note theo hash, không ghi trùng khi chạy lại" đã chốt ở refinement [case 03](case-03-sai-thu-muc.md) — không tự động xoá/sửa gì, chỉ đánh dấu.

**Đã implement + test:** `app/conflict_detection.py` (`find_potential_conflicts`, `append_conflict_flags`). Test bằng vector cố định (không phải hash-based như các test khác) để kiểm soát chính xác cosine similarity từng cặp — xác nhận đúng 3 vùng: cặp "cùng chủ đề khác số liệu" (similarity 0.9) → flag đúng; cặp gần trùng lặp (0.995) → không flag (nhường cho case 08); cặp khác chủ đề (0.0) → không flag. Cả 4 test trong `tests/test_conflict_detection.py` pass.

**Giới hạn cần biết:** ngưỡng 0.80/0.97 là điểm khởi đầu ước lượng, **chưa tune trên embedding thật** (BGE-m3 quá nặng để chạy trong môi trường verify này, test dùng vector giả có kiểm soát để xác nhận đúng logic, không xác nhận đúng ngưỡng số cho dữ liệu thật). Cần chạy thử trên corpus thật, xem phân bố similarity thực tế rồi hiệu chỉnh lại 2 mốc này. **Chưa wire vào `ingest()` mặc định** — để opt-in, gọi riêng sau khi ingest xong, tránh làm chậm/phức tạp luồng ingest chính khi ngưỡng còn chưa được kiểm chứng trên dữ liệu thật.

**Trạng thái:** **đã implement + test pass thật**.

---
[← Về index](index.md)
