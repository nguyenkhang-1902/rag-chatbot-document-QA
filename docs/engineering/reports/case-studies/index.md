# RAG Chatbot Simple — Case study chất lượng dữ liệu đầu vào (index)

Ngày bắt đầu: 2026-07-22. Cập nhật cấu trúc (tách mỗi case thành 1 file riêng): 2026-07-23. Hoàn thiện toàn bộ 10/10 case gốc + 1 mục bổ sung: 2026-07-23.

Mục đích: ghi lại phương án xử lý cho từng trường hợp dữ liệu đầu vào thực tế đã liệt kê, đi từng trường hợp 1 (step by step). Trước đây gộp chung trong 1 file `data-quality-solutions-log.md` (đã xoá) — tách ra để mỗi case dễ tra cứu/sửa riêng, không phải kéo 1 file rất dài.

**Trạng thái tổng:** **10/10 case gốc + case 11 (bổ sung) đều đã implement thật (code + test pass)**. Không còn case nào ở mức "chỉ thống nhất hướng".

## Danh sách case

| # | Trường hợp | Trạng thái |
|---|---|---|
| [00](case-00-mo-rong-du-lieu-test.md) | Chiến lược mở rộng bộ tài liệu test (bổ trợ) | ✅ Đã thảo luận (xem cập nhật hướng nguồn dữ liệu 2026-07-23 phiên sau) |
| [01](case-01-du-lieu-rac.md) | Dữ liệu rác (navigation menu, footer, cookie banner, artifact định dạng) | ✅ **Đã implement + test pass** (rule-based cleaning + boilerplate detection) |
| [02](case-02-thieu-metadata.md) | Quên đánh nhãn (thiếu metadata/label) | ✅ **Đã implement + test pass** (schema tự suy từ filesystem) |
| [03](case-03-sai-thu-muc.md) | Dữ liệu đặt sai thư mục | ✅ **Đã implement + test pass** (dept classifier 6/6 trên corpus thật) |
| [04](case-04-volume-lon.md) | Dữ liệu quá nhiều (volume lớn) | ✅ **Đã implement + test pass** (incremental ingest, fixture tài liệu dài 10 trang) |
| [05](case-05-thu-muc-long-sau.md) | Mỗi folder chứa nhiều thư mục con (cấu trúc lồng sâu) | ✅ **Đã implement + test pass** (tách department/subpath) |
| [06](case-06-dinh-dang-kem-cho-llm.md) | Tài liệu chưa định dạng tốt để LLM đọc/trích xuất | ✅ **Đã implement + test pass** (thu hẹp còn PDF nhiều cột + scan ảnh) |
| [07](case-07-tai-lieu-thieu-sai-loi.md) | Tài liệu thiếu / sai / lỗi | ✅ **Đã implement + test pass** (ingestion log + coverage + graceful failure) |
| [08](case-08-trung-lap.md) | Dữ liệu bị trùng lặp | ✅ **Đã implement + test pass** (exact-hash + semantic embedding, thiếu MinHash/LSH bề mặt) |
| [09](case-09-du-lieu-cu.md) | Nhầm với dữ liệu cũ (stale) | ✅ Đã thảo luận — **incremental ingest đã implement** (nền tảng dùng chung case 04) |
| [10](case-10-filename-content-khong-khop.md) | Tên file đúng nhưng nội dung bên trong khác hoàn toàn | ✅ **Đã implement + test pass** (keyword overlap tiêu đề/thân bài) |
| [11](case-11-content-conflict-detection.md) | Content conflict detection (bổ sung, không thuộc 10 case gốc) | ✅ **Đã implement + test pass** |
| [12](../technical-reports/retrieval-serving-optimization-report.md) | Retrieval quality + serving performance (Hybrid search, Reranker, Semantic cache, Streaming) | ✅ **Hoàn thành — xem báo cáo kỹ thuật riêng** (Recall@4 Dense 94.1%→Hybrid+Reranker 97.6%, p95 latency 5.09s/15.70s) |
| [13](../technical-reports/hardware-upgrade-benchmark-report.md) | Benchmark nâng cấp phần cứng: GPU-accelerate, scale corpus 2k→10k, so sánh LLM 7B vs 14B | ✅ **Hoàn thành — xem báo cáo kỹ thuật riêng** (GPU speedup ~7.7x cho Hybrid+Reranker; Recall@4 giảm 4.4-6.3 điểm % khi corpus lên 10k; root-cause xong lỗi #8 của case 12; giữ 7B, bỏ cơ chế gate) |

Tài liệu liên quan: File thiết kế ban đầu (`pivot-design.md`) và backlog rủi ro tổng (`risk-assessment.md`) đã chuyển vào [`../archive/`](../archive/) — 2 file đó là thiết kế/backlog gốc, không phải case study chi tiết.

---

## Tổng kết cuối cùng (2026-07-23, cập nhật phiên sau: thêm case 12)

Toàn bộ 10 case gốc + case 11 + case 12 đều đã có code thật + test pass, tổng cộng **129 test** trong `tests/` (đã cài đủ `fastapi`+`langchain-ollama`+`socksio` trong môi trường verify phiên này để chạy thật `test_api.py`/`test_chain.py`; chỉ còn `test_streamlit_app.py` bị bỏ qua vì thiếu `streamlit`). Cập nhật 2026-07-24: thêm cache `get_vectorstore()`/`get_embeddings()` (tránh reload BGE-m3 mỗi request — từng gây crash native trên Windows), batch embedding trong `find_semantic_duplicates` (giảm mạnh thời gian ingest corpus lớn), sửa `tokenize()` bỏ dấu tiếng Việt (BM25 Recall@4 trên gold set case-04: 61.1% → 100% sau fix), sửa 2 test `dept_classifier`/`title_mismatch` quét nhầm corpus thật mới (`data/raw/legal_real/`) — chi tiết xem [báo cáo tối ưu retrieval & serving](../technical-reports/retrieval-serving-optimization-report.md).

**Module code trong `app/`:** `pdf_loader.py` (case 06), `dedup.py` (case 08), `conflict_detection.py` (case 11), `dept_classifier.py` + `dir_mismatch.py` (case 03), `title_mismatch.py` (case 10), `text_cleaner.py` (case 01), `metadata_schema.py` (case 02+05), `ingestion_log.py` (case 07), `hybrid_retriever.py` + `reranker.py` + `semantic_cache.py` (case 12, mới). Ingest wire vào `app/ingest.py::ingest()` làm 1 pipeline thống nhất — chạy `python -m app.ingest data/raw` sẽ tự động: gắn metadata, dọn rác, cảnh báo sai thư mục/tiêu đề không khớp, loại trùng lặp (2 tầng), ghi log ingestion, coverage check, invalidate BM25 cache. Truy vấn wire vào `app/chain.py::answer()`/`stream_answer()` — hybrid search + semantic cache mặc định bật, reranker + streaming sẵn sàng bật qua `app/config.py::settings`.

**Nguyên tắc xuyên suốt đã giữ nhất quán:** ưu tiên rule-based/keyword-based (rẻ, kiểm chứng được) trước khi tính tới embedding, và chỉ tính tới embedding khi rule-based thật sự không đủ (Case 8 tầng 2, Case 11) — **chủ động không dùng LLM-as-judge** cho toàn bộ 12 case vì chi phí (thời gian + độ tin cậy phán đoán chủ quan) không đáng so với lợi ích ở quy mô dự án. Mọi cơ chế phát hiện lỗi đều **verify trên chính corpus thật** (`data/raw/`) hoặc benchmark thật (case 12: BM25-only Recall@4 = 61.1% đo thật trên gold set case 04) trước khi tin dùng — cách này bắt được nhiều lỗi tune thực tế (ngưỡng multi-column PDF ở case 06, từ khoá department ở case 03, false positive markdown-table ở case 01, sai công thức RRF trong 1 test tự viết ở case 12) mà nếu chỉ tin vào thiết kế lý thuyết sẽ không phát hiện ra.

**Cập nhật 2026-07-25: Recall@k/MRR/p95 latency thật cho case 12 đã đo xong đầy đủ.** Recall@4/MRR trên benchmark Zalo Legal Text Retrieval (793 câu hỏi thật, corpus 2,000 văn bản luật thật): Dense-only 94.1%→Hybrid 96.0%→Hybrid+Reranker 97.6% (MRR 0.863→0.868→0.904). p95 latency thật: Baseline/Optimized (không reranker) 5.09s, Optimized+Reranker 15.70s (chậm gấp ~3 lần — đánh đổi chất lượng/tốc độ thật, xem bảng quyết định theo tình huống trong báo cáo). Rà soát code sau khi có số liệu phát hiện + sửa 3 bug thật: (1) `Reranker` bị tạo mới mỗi request thay vì cache (cùng loại lỗi đã fix cho `get_vectorstore()`), (2) test suite vô tình phụ thuộc giá trị `USE_RERANKER` trong `.env` máy chạy, (3) `bench_latency.py::_measure_ttft()` không kiểm soát `use_reranker` gây đo nhầm TTFT lẫn chi phí reranker. 131 test pass. `.env` chốt `USE_RERANKER=false` làm mặc định chạy/demo (ưu tiên phản hồi nhanh), số Recall/MRR 97.6%/0.904 vẫn dùng được cho CV vì đo độc lập qua `eval_zalo_recall.py`. Chi tiết xem [báo cáo tối ưu retrieval & serving](../technical-reports/retrieval-serving-optimization-report.md).

**Cập nhật 2026-07-29 (case 13 — benchmark nâng cấp phần cứng, máy mới có GPU RTX 3050):** GPU-accelerate embedding/reranker qua `app/device.py` — riêng bước Hybrid+Reranker nhanh hơn ~7.7 lần (2h42m → 21 phút cho 793 câu). Scale corpus từ ~2.000 lên ~10.000 văn bản (28.882 chunk): Recall@4 giảm 4.4-6.3 điểm % ở cả 3 chiến lược (Hybrid+Reranker 97.7%→93.3%) — trả lời dứt điểm câu hỏi "accuracy có giảm khi corpus lớn hơn không", đồng thời cho thấy khoảng cách giữa Hybrid+Reranker và Dense-only NỚI RỘNG khi corpus lớn (4.1→6.0 điểm %). Root-cause xong lỗi #8 của case 12: BM25 lookup tăng 8.60 lần khi corpus chỉ tăng 4.86 lần (super-linear, do `BM25Okapi` linear-scan không có inverted index). Hai giả thuyết tối ưu bị BÁC BỎ bằng dữ liệu thật: confidence-gated reranker (chậm hơn 4.2 lần mà recall không đổi → giữ `reranker_gate_threshold=None`) và LLM 14B (chậm hơn 2.9-4.2 lần mà không thấy chất lượng tốt hơn → giữ `qwen2.5:7b-instruct`). Ngoài ra xác minh được root-cause của việc gate thất bại: điểm `relevance` của Chroma không phải cosine chuẩn hoá [0,1] mà có dạng `1 − khoảng_cách_L2`, có thể âm (`−0.414 = 1 − √2` với 2 vector trực giao) nên ngưỡng cố định 0.60 gần như không bao giờ đạt. 160 test pass, 4 skipped. Chi tiết xem [báo cáo benchmark nâng cấp phần cứng](../technical-reports/hardware-upgrade-benchmark-report.md).

**Việc còn lại (ghi nhận rõ ràng để không quên):** Case 8 bước 3 (MinHash/LSH bề mặt); Case 10 chỉ bắt được lệch từ vựng rõ rệt, chưa bắt diễn đạt đồng nghĩa; ngưỡng similarity 0.80/0.97 ở case 11 và 0.95/0.97 ở case 12 chưa tune trên embedding thật; nguyên nhân B≈A ở lần đo p95 mới (BM25 build cost tăng theo quy mô corpus 2.000 văn bản, nghi vấn nhưng chưa root-cause dứt điểm bằng profiling thật) — case 12 đã ghi nhận, chưa điều tra sâu hơn; quyết định sửa `gold_set_zalo.json` cho case `24_2020_nđ-cp_12.md` (446→447/447) vẫn chưa chốt.

---
