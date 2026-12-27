# Checklist: 3 cải tiến nhanh cho ingestion pipeline

Ngày: 2026-09-18.

## Bối cảnh

Brainstorm ở phiên trước (không có case-study riêng, đúc kết trực tiếp từ trao đổi) rà lại toàn bộ ingestion pipeline (`app/ingest.py` + các module vệ tinh: `text_cleaner.py`, `dedup.py`, `dept_classifier.py`, `dir_mismatch.py`, `title_mismatch.py`, `injection_guard.py`, `pii_guard.py`, `ingestion_log.py`) và liệt kê một backlog cải tiến, xếp theo Impact/Effort. 3 việc dưới đây là nhóm "quick win" được chọn làm trước — effort thấp, không đụng vào logic retrieval/dedup cốt lõi đang chạy ổn định (97.7% Recall@4).

**Nguyên tắc khi làm:** mỗi việc phải chạy lại toàn bộ 165 test tự động sau khi sửa (không phá hành vi hiện tại), và thêm test mới cho đúng hành vi mới thêm — theo `superpowers:test-driven-development` (viết test trước khi sửa code chính).

---

## 1. Manifest ghi an toàn hơn (atomic write + backup)

**Vấn đề:** `_save_manifest()` ghi đè trực tiếp lên `.ingest_manifest.json` — nếu tiến trình bị ngắt giữa lúc ghi (crash, kill, mất điện), file có thể hỏng dở dang → lần ingest sau không đọc được manifest, hệ thống coi toàn bộ dữ liệu là mới, phải re-ingest lại từ đầu.

- [x] Viết test: giả lập ghi bị ngắt giữa chừng (hoặc test đơn giản hơn: file `.tmp` tồn tại nhưng file chính chưa được thay) → xác nhận file manifest chính không bị hỏng.
- [x] Sửa `_save_manifest()`: ghi ra file tạm (`<manifest_path>.tmp`) trước, dùng `os.replace()` để đổi tên sang tên chính (atomic trên Windows/Linux/Mac).
- [x] Trước khi ghi đè bản mới, copy bản hiện có (nếu tồn tại) sang `<manifest_path>.bak`.
- [x] Sửa `_load_manifest()`: nếu file chính lỗi JSON (`json.JSONDecodeError`), thử fallback đọc `.bak` trước khi coi như mất trắng (log rõ đã fallback).
- [x] Chạy lại 165 test hiện có — xác nhận không có gì vỡ.
- [x] Test thủ công: ingest thật 1 đợt nhỏ, xác nhận `.ingest_manifest.json.bak` được tạo đúng lúc. (kiểm qua test tích hợp `test_ingest_creates_manifest_backup_after_second_run`, chưa chạy tay trên `data/raw` thật)

---

## 2. Dead-letter cho file ingest lỗi liên tục + phân biệt lỗi tạm thời/vĩnh viễn

**Vấn đề:** mọi file lỗi parse hiện bị gộp chung vào `failures`, không đánh dấu vào manifest → lần ingest sau **tự động thử lại vô thời hạn**, kể cả file hỏng vĩnh viễn (không bao giờ parse được) — lãng phí, và không ai chủ động biết cần can thiệp.

- [x] Viết test: 1 file lỗi liên tục qua N lần ingest giả lập → sau ngưỡng N, file bị chuyển vào dead-letter, không còn nằm trong `failures` của lần ingest tiếp theo.
- [x] Thêm cơ chế đếm số lần lỗi **liên tiếp** cho mỗi `rel_path` — lưu riêng (không lẫn vào manifest chính, tránh làm rối field `hash`), VD file `.ingest_fail_counts.json`.
- [x] Chọn ngưỡng N (đề xuất N=3) — vượt ngưỡng thì ghi vào `.ingest_dead_letter.json` và **ngừng tự động xử lý file đó** ở các lần ingest sau (bỏ qua khỏi `to_process`, có log rõ ràng).
- [x] Phân loại lỗi khi bắt exception trong `ingest()`: `PermissionError`/`OSError` (khả năng file đang bị khoá bởi ứng dụng khác) → coi là tạm thời, **không** tăng fail-count; các exception khác (parse lỗi thật) → tăng fail-count.
- [x] Reset fail-count về 0 khi 1 file trước đó lỗi nay ingest thành công (đổi nội dung/fix xong).
- [x] Thêm `dead_letter_count` vào `report` trả về của `ingest()` và vào dòng in ra console.
- [x] Chạy lại 165 test hiện có.

---

## 3. Thư viện boilerplate tích luỹ qua nhiều lần ingest

**Vấn đề:** `detect_boilerplate_lines()` chỉ phát hiện rác lặp lại trong phạm vi các document **cùng 1 đợt ingest** (cần đủ `min_doc_count`/`min_doc_fraction`) — ingest lẻ tẻ vài file mỗi lần thì cơ chế này gần như vô dụng, rác không bị lọc.

- [x] Viết test: đợt ingest 1 phát hiện boilerplate X → lưu lại; đợt ingest 2 chỉ có 1 file mới (không đủ để tự phát hiện X theo ngưỡng tần suất) nhưng vẫn phải bị strip X vì đã có trong thư viện đã biết.
- [x] Thêm file persistent `.known_boilerplate.json` (danh sách dòng đã xác nhận là boilerplate qua các lần ingest trước).
- [x] Trong `ingest()`: load `.known_boilerplate.json` trước, strip các dòng đã biết khỏi mọi document **trước khi** chạy `detect_boilerplate_lines()` của đợt hiện tại.
- [x] Vẫn chạy `detect_boilerplate_lines()` trên đợt hiện tại như cũ để tìm pattern **mới** → hợp nhất (union) vào danh sách đã biết, ghi lại `.known_boilerplate.json`.
- [x] Cân nhắc: có cần giới hạn kích thước thư viện này không (tránh phình to vô hạn theo thời gian)? Nếu chưa cần ở quy mô hiện tại thì ghi rõ note "chưa cần" giống các chỗ khác trong project (semantic cache, v.v.) thay vì tự thêm giới hạn chưa có bằng chứng cần. → **Chưa cần**: không giới hạn kích thước, giống nguyên tắc đã áp dụng cho semantic cache/known_boilerplate ở quy mô hiện tại.
- [x] Chạy lại 165 test hiện có.

---

## Ngoài phạm vi checklist này (backlog đã bàn nhưng chưa làm)

Ghi lại để không quên, **không làm trong đợt này**:
- ~~Dedup chuyển sang tái dùng ANN index (HNSW) thay vì so brute-force~~ ✅ **Đã làm (2026-09-21)** — xem `app/dedup.py::find_semantic_duplicates` (phần so sánh trong cùng batch dùng `hnswlib`, phần so với store vốn đã dùng HNSW nội bộ của Chroma).
- Đánh giá PDF→Markdown converter (PyMuPDF4LLM) thay heuristic tự viết — cần benchmark lại trên 793 câu hỏi trước khi đổi, rủi ro thụt lùi nếu không đo.
- Phân loại phòng ban bằng embedding/centroid, hoặc thêm bước xác nhận lúc upload.
- Gộp các file cảnh báo rời rạc (dept/title mismatch, injection, PII) thành 1 hàng đợi review (Streamlit).
- Gold-set + tune ngưỡng dedup theo từng loại văn bản pháp luật — **hoãn**, chỉ làm khi log thực tế cho thấy vấn đề thật (tránh tune sớm khi chưa có bằng chứng cần).
- Dashboard theo dõi xu hướng log ingest theo thời gian.
