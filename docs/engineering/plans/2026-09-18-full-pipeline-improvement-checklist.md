# Checklist tổng: cải thiện toàn bộ pipeline (6 tầng)

Ngày: 2026-09-18.

> [!IMPORTANT]
> ⏸️ **Dự án tạm dừng phát triển thêm tại đây (2026-09-24)** — chuyển hướng sang dự án Graph RAG chatbot khác. Tất cả mục 🟢 và phần lớn 🟡 trong checklist này đã xong (xem đánh dấu bên dưới). Còn dở: thử nghiệm word segmentation cho BM25 (script đã viết, chưa chạy lấy kết quả) — xem [docs/learning/04-toi-uu-llm-serving-va-nlp-tien-xu-ly.md](../../learning/04-toi-uu-llm-serving-va-nlp-tien-xu-ly.md). Các mục n8n workflow và 🔴 hoãn vẫn chưa làm, để nguyên nếu quay lại sau.

## Bối cảnh

Rà lại toàn bộ kiến trúc theo từng tầng (Ingestion → Indexing/Storage → Retrieval → Rerank → Guardrail/Cache → Orchestration/Serving) qua trao đổi trực tiếp, không có case-study/report riêng cho từng mục — checklist này là bản gộp cuối để bắt tay cải thiện. Ban đầu Retrieval (tầng 3) và Rerank (tầng 4) không có mục mới — phần hiệu chỉnh ngưỡng rerank đã có kế hoạch riêng, xem `2026-07-27-hardware-upgrade-benchmark-design.md` — sau đó bổ sung 1 mục Retrieval (word segmentation) ở phiên 2026-09-21.

**Nguyên tắc chung:** mỗi việc phải có test (mới hoặc chạy lại 165 test hiện có) trước khi coi là xong — theo `superpowers:test-driven-development`. Ưu tiên 🟢 làm trước, 🟡 làm sau, 🔴 hoãn (chỉ làm khi có bằng chứng thật cần).

---

## Tầng 1 — Ingestion

Đã tách thành checklist riêng, chi tiết từng bước con: **[2026-09-18-ingestion-quick-wins-checklist.md](2026-09-18-ingestion-quick-wins-checklist.md)**.

- [x] 🟢 Manifest ghi atomic (file tạm + rename) + backup `.bak`
- [x] 🟢 Dead-letter + phân biệt lỗi tạm thời/vĩnh viễn khi ingest fail
- [x] 🟢 Thư viện boilerplate tích luỹ qua nhiều lần ingest
- [x] 🟡 Dedup chuyển sang tái dùng ANN index (HNSW) thay vì so brute-force
  > ✅ `app/dedup.py::find_semantic_duplicates` — phần so sánh TRONG CÙNG batch (trước là vòng lặp Python O(n²)) nay dùng `hnswlib` (đã có sẵn qua `chroma-hnswlib`, dependency của chromadb, không cần cài thêm). Phần so với store vốn đã dùng HNSW nội bộ của Chroma (`similarity_search_by_vector`), không đổi.
- [ ] 🟠 Đánh giá PDF→Markdown converter (PyMuPDF4LLM) — benchmark lại trên 793 câu hỏi trước khi đổi
- [ ] 🟠 Phân loại phòng ban bằng embedding/centroid thay vì đếm từ khoá — cần tập tài liệu "đã xác nhận đúng" trước
- [ ] 🔴 Gold-set + tune ngưỡng dedup theo từng loại văn bản pháp luật — hoãn tới khi log cho thấy vấn đề thật

## Tầng 3 — Retrieval (bổ sung 2026-09-21, ngoài phạm vi gốc của checklist)

- [ ] 🟠 **Word segmentation tiếng Việt thật cho BM25** — hiện `app/hybrid_retriever.py::tokenize()` chỉ tách theo âm tiết (`\w+`), "học máy" → `["hoc","may"]` thay vì ghép cụm `hoc_may`. Cần benchmark trước khi đổi (rủi ro: thư viện tách sai tên riêng/thuật ngữ chuyên ngành có thể làm BM25 tệ hơn).
  > 🚧 Đã cài `pyvi` + viết script benchmark [scripts/quality_fixtures/eval_word_segmentation_bm25.py](../../../scripts/quality_fixtures/eval_word_segmentation_bm25.py) (so sánh Recall@4/MRR trên gold set nhỏ 18 câu, không cần BGE-m3 nên chạy nhanh) — **chưa chạy lấy kết quả**, dự án tạm dừng trước khi hoàn tất. Xem ghi chú đầy đủ ở [docs/learning/04-toi-uu-llm-serving-va-nlp-tien-xu-ly.md](../../learning/04-toi-uu-llm-serving-va-nlp-tien-xu-ly.md).

## Tầng 2 — Indexing/Storage

- [x] 🟢 **Cảnh báo khi cache singleton lệch config**: log warning (hoặc assert) nếu `settings.embedding_model`/`settings.chroma_path` đổi mà instance đã cache trong RAM chưa được reset — tránh lỗi "âm thầm dùng cấu hình cũ" khi có người quên gọi `reset_vectorstore_cache()`.
- [x] 🟢 **Ghi rõ trong docs**: đổi `embedding_model` bắt buộc phải re-embed toàn bộ (`ingest(force=True)`) — thêm dòng cảnh báo ngay trong code/README chỗ đổi setting này, tránh quên.
- [x] 🟡 **Chiến lược backup thư mục Chroma persist** — ít nhất là copy định kỳ ra 1 nơi khác (script cron/n8n), phòng hỏng đĩa. Chưa cần replication phức tạp ở quy mô hiện tại.
  > ✅ `scripts/backup_chroma.py` — copy `chroma.sqlite3` qua SQLite Online Backup API + copy trực tiếp file `.bin`/`.pickle`, tự xoay vòng giữ N bản gần nhất (`--keep`, mặc định 7). Đã chạy thử thật trên `chroma_db` (272.8 MB) — OK. ⚠️ Chưa đặt lịch tự động (cron/Task Scheduler/n8n) — cần bạn tự cấu hình theo máy đang dùng, script chỉ mới chạy tay được.

## Tầng 5 — Guardrail & Cache

- [x] 🟢 **Semantic cache: đổi eviction từ FIFO sang LRU** (loại bỏ entry lâu không được hỏi lại, không phải entry cũ nhất theo thời gian thêm vào) — sửa nhỏ trong logic `put()`.
- [x] 🟢 **Semantic cache: thêm TTL an toàn** (VD tự hết hạn sau N giờ) làm lưới an toàn thứ 2, phòng trường hợp có đường update dữ liệu nào đó quên gọi xoá cache.
- [ ] 🟡 **`pii_guard`: thêm pattern PII đặc thù y tế** — mã hồ sơ bệnh án, số thẻ BHYT (không chỉ email/SĐT/CCCD hiện tại) — đúng loại dữ liệu nhạy cảm nhất trong bối cảnh bệnh viện mà hiện chưa phủ.
- [ ] 🟠 Cơ chế thực sự **chặn/che nội dung** khi bị flag injection/PII (hiện chỉ cảnh báo, nội dung vẫn được index và trả lời được) — cần bàn kỹ vì đổi từ soft-gate sang có-chặn là đổi nguyên tắc thiết kế đang dùng nhất quán toàn pipeline, không làm vội.

## Tầng 6 — Orchestration & Serving

- [x] 🟢🔺 **Ưu tiên cao nhất của cả checklist**: đảm bảo `POST /admin/reindex` luôn được gọi ngay sau khi ingest chạy xong. Hiện tại ingest là tiến trình CLI tách biệt, tự gọi refresh/clear cache trong chính nó **không có tác dụng gì lên server thật đang chạy** — quên gọi endpoint này là lỗi **im lặng, không cảnh báo**, server tiếp tục trả lời sai theo dữ liệu cũ vô thời hạn. Cách sửa rẻ nhất: viết 1 script/wrapper gọi `ingest()` xong tự động `curl POST /admin/reindex` liền — hoặc để n8n làm 2 bước này nối tiếp nhau (xem mục n8n bên dưới, đây là chỗ n8n giải quyết gọn nhất).
  > ✅ Đã làm phần **code**: [scripts/ingest_and_reindex.py](../../../scripts/ingest_and_reindex.py) — chạy `python scripts/ingest_and_reindex.py [root_dir] [--force] [--admin-url ...]` thay cho `python -m app.ingest` đơn lẻ, tự gọi reindex ngay sau, báo lỗi rõ ràng ra `stderr` (exit code 1) nếu server không phản hồi. ⚠️ Vẫn cần đổi **thói quen dùng lệnh này thay lệnh cũ**, hoặc dựng workflow n8n (xem mục bên dưới — n8n là công cụ ngoài, chưa dựng được từ phiên này).
- [x] 🟡 **Giới hạn tổng độ dài context đưa vào prompt** — hiện `format_docs()` nối toàn bộ chunk không kiểm tra tổng độ dài so với `ollama_num_ctx`; vượt giới hạn sẽ bị cắt âm thầm phía model mà không cảnh báo. Thêm log warning (hoặc cắt bớt có kiểm soát) khi context ước tính vượt ngưỡng.
  > ✅ `app/chain.py::_fit_context_to_budget()` — cắt bớt chunk ít liên quan nhất (giữ thứ tự, ≥1 chunk) khi ước tính (chars/4) vượt `ollama_num_ctx` trừ hao prompt+completion, log warning khi cắt. Áp dụng cho cả `build_chain()` (dùng bởi `/chat`) và `prepare_stream_answer()` (dùng bởi `/chat/stream`) — sources trả về khớp đúng chunk thật sự đưa vào prompt.
- [x] 🟡 **Thêm xác thực cơ bản cho `/admin/reindex`** (API key đơn giản qua header) — hiện endpoint quản trị không có access control.
  > ✅ `settings.admin_api_key` (env `ADMIN_API_KEY`, mặc định `None` = tắt) + header `X-Admin-Api-Key`, so sánh bằng `secrets.compare_digest` (constant-time). `scripts/ingest_and_reindex.py` tự đính kèm header khi đã cấu hình key.
- [ ] 🔴 Cache dùng chung giữa nhiều worker process (Redis...) — chỉ cần khi thật sự scale ngang nhiều worker, chưa cần ở quy mô hiện tại.

## Lớp điều phối mới — n8n

Không thay thế logic xử lý dữ liệu (vẫn ở Python, đã test kỹ) — n8n chỉ làm lớp **trigger/thông báo/human-in-the-loop** bao quanh:

- [ ] 🟢 **Workflow "ingest xong tự gọi reindex"** — 2 bước nối tiếp (chạy `python -m app.ingest` → `POST /admin/reindex`), sửa dứt điểm bug im lặng ở tầng 6 mục đầu tiên, không cần tự viết script wrapper riêng.
  > Tạm thời đã có bản thay thế bằng code: `scripts/ingest_and_reindex.py` (xem tầng 6). Dựng workflow n8n thật vẫn cần làm trong UI n8n — không tự động hoá được từ phiên chat này.
- [ ] 🟡 **Trigger ingest tự động** theo lịch (cron) hoặc khi có file mới trong thư mục theo dõi — thay chạy CLI tay.
- [ ] 🟡 **Hàng đợi review cho các flag soft-gate** (dept/title mismatch, injection, PII) — n8n đọc file flag, bắn Slack/email kèm nút duyệt — thay cho ý tưởng "dựng UI Streamlit riêng".
- [ ] 🟡 **Cảnh báo dead-letter** (nối với mục dead-letter ở tầng 1) — n8n theo dõi file dead-letter, báo ngay khi có file mới cần người can thiệp.

---

## Hoãn / ngoài phạm vi (ghi lại để không quên, chưa làm)

- Dashboard theo dõi xu hướng log ingest theo thời gian.
- Cơ chế chặn/xoá tự động (thay vì chỉ flag) cho injection/PII — cần bàn kỹ trước vì đổi nguyên tắc thiết kế.
- Gold-set + tune ngưỡng dedup theo từng loại văn bản pháp luật.
- Multi-worker cache dùng chung (Redis) cho semantic cache/reranker.
