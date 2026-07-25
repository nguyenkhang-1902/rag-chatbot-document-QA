[← Về index](index.md)

# Case 4: Dữ liệu quá nhiều (volume lớn)

**Vấn đề:** khi corpus tăng, chi phí embedding/tốc độ retrieval giảm, rebuild index tốn dần theo thời gian.

**Phương án phổ biến nhất (rẻ → tốn hơn):**

1. **Chunking hợp lý + metadata filtering** — chunk ~200-500 token kèm overlap, kèm metadata (department, date) để hard-filter trước similarity search, giảm không gian tìm kiếm.
2. **Hierarchical/parent-child chunking** — index summary cấp section trước, chỉ đào sâu full text khi summary match, giảm số vector cần so sánh.
3. **Incremental indexing** — chỉ re-embed file thay đổi (theo hash/mtime), không rebuild toàn bộ index mỗi lần có update.
4. **Horizontal sharding / ANN index chuyên dụng** — chỉ cần khi chạm ngưỡng hạ tầng thật (~1 triệu vector, xem risk-assessment gốc trong `../archive/`).

**Áp dụng cho project này:** ở mức 6→~30 tài liệu (kể cả kế hoạch mở rộng 5x, xem [case 00](case-00-mo-rong-du-lieu-test.md)), chưa chạm ngưỡng nào cần bước 3-4 (khi viết lần đầu). Bước 1 gần như miễn phí vì đã có metadata `department` từ [case 02](case-02-thieu-metadata.md).

**Nguồn:**
- [Chunking Strategies for RAG — Atlan](https://atlan.com/know/chunking-strategies-rag/)
- [Scalable RAG: How to Index 40,000+ Documents for AI — Arsturn](https://www.arsturn.com/blog/indexing-40000-documents-for-rag-a-guide-to-scalable-solutions)
- [Incremental Indexing Strategies for Large RAG Systems — Medium](https://medium.com/@vasanthancomrads/incremental-indexing-strategies-for-large-rag-systems-e3e5a9e2ced7)

## Refinement (2026-07-23) — chọn chunk size bằng eval, không đoán; cách đo tốc độ

*Chọn chunk size:* baseline 200-500 token/chunk, overlap 10-20% — chỉ là điểm bắt đầu, phải verify bằng eval vì phụ thuộc loại nội dung (chính sách dài khác FAQ ngắn khác bảng biểu).

*Cách test:* cần 1 "gold set" — bộ câu hỏi mẫu kèm biết trước chunk/tài liệu chứa đáp án đúng. Đo Recall@k và MRR cho từng cấu hình chunk (thử vài mức size/overlap), đo thêm ở tầng câu trả lời bằng RAGAS/LLM-as-judge vì Recall@k tốt chưa chắc câu trả lời cuối đúng. Chạy cùng bộ câu hỏi qua các cấu hình, chọn cấu hình điểm cao nhất — không chọn theo cảm tính. Re-run khi corpus đổi nhiều.

*Đo tốc độ — tách 2 loại, không gộp:*
- Ingestion throughput: đo bằng `time` đơn giản, log theo file/chunk (chunk/giây), theo dõi regression khi corpus tăng.
- Query latency: tách retrieval time (Chroma search) khỏi generation time (Ollama) — bottleneck thường ở generation, đo gộp sẽ không biết tối ưu chỗ nào có ý nghĩa. Chạy 20-50 câu hỏi, lấy p50/p95 thay vì đo 1 lần.

*Trade-off cần nhớ:* chunk lớn → ít vector → search nhanh hơn nhưng context đưa vào LLM to hơn → generation chậm/tốn hơn; chunk nhỏ → ngược lại. Quyết định chunk size phải dựa cả recall lẫn latency, không chỉ chất lượng.

## Cập nhật thực thi (2026-07-23) — Incremental ingest đã implement

Bước 3 (incremental indexing) đã được xây thật trong `app/ingest.py`, không còn là "ghi nhận trước". Cơ chế: manifest JSON (`.ingest_manifest.json`, mặc định đặt trong `root_dir`) lưu hash SHA-256 nội dung theo từng `source` path sau mỗi lần ingest.

- File hash không đổi → **bỏ qua hoàn toàn, không đọc lại** (`files_skipped_unchanged`).
- File mới → ingest bình thường.
- File đã đổi hash → **xoá chunk cũ theo metadata `source`** (`store.get(where={"source": path})` rồi `store.delete(ids=...)`) trước khi ingest bản mới, tránh chunk cũ tồn đọng lẫn với bản mới.
- File bị xoá khỏi đĩa nhưng còn trong manifest → cũng dọn chunk tương ứng.
- Có `force=True` để bỏ qua manifest, ingest lại toàn bộ khi cần (đổi chunk_size/embedding model).

Đã test end-to-end bằng `Chroma` thật + `FakeEmbeddings` (không cần model thật) trong `tests/test_ingest.py` — 4 kịch bản đều pass: (1) 2 file mới → ingest hết, (2) chạy lại không đổi gì → skip cả 2, không đọc lại file nào, (3) sửa 1 file → chỉ ingest lại đúng file đó, chunk cũ bị xoá sạch (verify bằng nội dung chunk còn lại), (4) xoá 1 file khỏi đĩa → chunk tương ứng bị dọn khỏi Chroma. Đây cũng là nền tảng dùng chung với [case 09](case-09-du-lieu-cu.md) (re-ingest khi dữ liệu stale).

**Trạng thái:** incremental ingest (bước 3) **đã implement + test pass thật**. Các bước còn lại (1, 2, 4) vẫn ở mức thống nhất hướng.

## Fixture tài liệu dài (2026-07-23) — kiểm tra chunking có "mất hiểu" khi tài liệu 8-10+ trang

Câu hỏi cụ thể cần trả lời: khi 1 tài liệu dài (8-10+ trang) đi qua `split_documents` (chunk_size=800, overlap=100), thông tin nằm rải rác trong tài liệu — đặc biệt càng về giữa/cuối — có bị cắt đôi giữa ranh giới chunk khiến không chunk nào chứa đủ thông tin để trả lời đúng không?

**Fixture:** `tests/fixtures/case04_large_doc/`
- `so-tay-nhan-vien-tong-hop.md` — tài liệu HR tổng hợp 19 mục (tuyển dụng, thời giờ làm việc, nghỉ phép, làm việc từ xa, phúc lợi, đánh giá hiệu suất, kỷ luật, bảo mật, chấm dứt HĐLĐ, đào tạo, an toàn lao động, công tác phí, CNTT, quỹ tương trợ, xung đột lợi ích, xe đưa đón, FAQ...), nội dung không trùng với `hr/chinh-sach-luong.md` đã có (tránh trigger nhầm [case 11](case-11-content-conflict-detection.md)). 4.388 từ — **render thử bằng `pandoc --pdf-engine=xelatex` ở định dạng 12pt/lề 2.54cm/giãn dòng 1.15 (giống Word thật) ra đúng 10 trang**, đạt yêu cầu "8-10 trang tối thiểu".
- `gold_set.json` — 18 fact cụ thể (số liệu, mốc thời gian) rải đều theo vị trí: `beginning` (mục I-III), `early_middle`/`middle`/`late_middle` (mục IV-XV), `end` (mục XVII-XIX) — để kiểm tra riêng hiện tượng "lost in the middle" chứ không chỉ test chung chung.

**Test đã chạy (`tests/test_large_document_chunking.py`, 7 test, pass hết) — chỉ ở mức chunking, KHÔNG cần embedding thật:**
- Guard chống tài liệu bị rút gọn vô tình dưới ngưỡng 8 trang.
- Cả 18 fact còn khớp đúng với tài liệu gốc (tránh gold set "ảo" nếu tài liệu bị sửa sau mà quên cập nhật gold set).
- **Ở chunk_size=800/overlap=100 (đúng cấu hình production): 18/18 fact còn nguyên vẹn trong ít nhất 1 chunk — không bị cắt đôi.**
- Breakdown theo vị trí (beginning/middle/end): cả 3 nhóm đều 100%, không có dấu hiệu fact ở giữa/cuối bị mất nhiều hơn fact ở đầu.
- So sánh 3 mức chunk_size (300/30, 800/100, 1600/150, test tham số hoá): **cả 3 mức đều giữ nguyên 100% fact** — kết quả này một phần do fixture cố tình viết mỗi fact thành 1 câu/đoạn ngắn, tự chứa (~100-250 ký tự) thay vì chôn giữa đoạn văn dài; đây là **giới hạn cần biết** của test này — nó xác nhận splitter không phá vỡ fact được viết rõ ràng, nhưng chưa stress-test trường hợp fact nằm giữa 1 đoạn văn dài không ngắt câu tự nhiên (rủi ro thật hơn với tài liệu chép nguyên văn từ nguồn khác, ít kiểm soát cấu trúc).

**Giới hạn quan trọng — đây chỉ là điều kiện CẦN, chưa phải ĐỦ:** test trên chỉ xác nhận "fact còn nằm trong 1 chunk nào đó", KHÔNG xác nhận "khi hỏi câu hỏi tự nhiên, hệ thống retrieval (BGE-m3 + Chroma similarity search) có thực sự lấy đúng chunk đó vào top-k không". Phần Recall@k/MRR thật **không chạy được trong sandbox verify** (BGE-m3 quá nặng để tải, như đã ghi nhận ở [case 06](case-06-dinh-dang-kem-cho-llm.md)/[case 11](case-11-content-conflict-detection.md)).

**Script eval thật, chạy trên máy có Ollama/BGE-m3 thật:** `scripts/quality_fixtures/eval_large_doc_recall.py` — ingest fixture vào 1 Chroma collection tạm, chạy `similarity_search` thật cho từng câu hỏi trong gold set (không cần Ollama chạy vì chỉ test retrieval, không sinh câu trả lời), tính Recall@k (theo `settings.retriever_top_k`, mặc định 4) và MRR, in breakdown theo vị trí để biết cụ thể có "lost in the middle" hay không. Chạy: `python scripts/quality_fixtures/eval_large_doc_recall.py`.

**Trạng thái:** chunking-level test **đã chạy + pass thật** trong sandbox. Retrieval-level eval (script đã viết, logic đã review kỹ theo đúng API đã dùng ở `test_vectorstore.py`) **cần chạy trên máy người dùng** để có số Recall@k/MRR thật — đúng theo kế hoạch "chọn chunk size bằng eval, không đoán" đã chốt ở refinement phía trên.

---
[← Về index](index.md)
