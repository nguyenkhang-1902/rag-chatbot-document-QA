[← Về index](../case-studies/index.md)

# Báo cáo kỹ thuật: Tối ưu Retrieval & Serving — RAG Chatbot Document QA

Ngày: 2026-07-23 → 2026-07-25.

## 1. Giới thiệu dự án

RAG chatbot hỏi-đáp trên tài liệu nội bộ (`.md`/`.docx`/`.pdf`): ingest tài liệu → embed → lưu vector store → truy hồi (retrieval) → sinh câu trả lời có trích nguồn qua LLM. Chạy hoàn toàn local, không phụ thuộc API bên thứ ba trả phí/giới hạn quota.

Báo cáo này ghi lại phần **tối ưu chất lượng truy hồi + hiệu năng phục vụ**, sau khi phần **xử lý dữ liệu đầu vào** (rác, thiếu metadata, sai thư mục, trùng lặp, v.v.) đã hoàn thành ở các case riêng (xem `index.md`).

## 2. Cấu hình môi trường

| | |
|---|---|
| Máy đo (dev + benchmark) | Windows 11 Home |
| CPU | Intel Core i5-11400H @ 2.70GHz |
| GPU | Không có |
| RAM | 15.7 GB |
| LLM runtime | Ollama, model `qwen2.5:3b-instruct` (bản 3B — máy không GPU, không đủ tài nguyên chạy ổn định bản 7B mặc định) |
| Embedding runtime | CPU-only qua `sentence-transformers`/`HuggingFaceEmbeddings` |

## 3. Lựa chọn công nghệ & lý do

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Orchestration | LangChain | Tận dụng ecosystem có sẵn (retriever, chain, streaming) thay vì tự viết pipeline |
| Vector store | ChromaDB (embedded, persist local) | Không cần service/Docker riêng như Qdrant, phù hợp quy mô cá nhân |
| Embedding | `BAAI/bge-m3` | Chất lượng tiếng Việt + Anh đã kiểm chứng ở phiên bản project trước đó |
| LLM | Ollama, Qwen2.5 (3B/7B tuỳ tài nguyên máy) | Chạy local, bỏ phụ thuộc quota API ngoài (Groq/OpenRouter); context length mở qua `num_ctx` thay vì bị khoá cứng |
| Sparse retrieval | BM25 (`rank-bm25`) | Bù điểm yếu của dense retrieval với từ khoá hiếm gần như tuyệt đối (số hiệu văn bản, "Điều 15", tên riêng) — các token này thường thiếu tín hiệu trong không gian embedding đa ngôn ngữ |
| Kết hợp kết quả | Reciprocal Rank Fusion (RRF, Cormack et al. 2009) | BM25 score và cosine similarity không cùng thang đo — RRF dựa trên thứ hạng, tránh phải chuẩn hoá/tune trọng số dễ vỡ khi corpus đổi |
| Reranker | Cross-encoder `BAAI/bge-reranker-v2-m3` | Chấm điểm lại từng cặp (câu hỏi, tài liệu) chính xác hơn bi-encoder (embed rồi so cosine) vì đọc cả 2 văn bản cùng lúc — chỉ áp dụng sau hybrid search (vài chục ứng viên), không áp dụng toàn corpus vì chi phí cao |
| Cache câu trả lời | Semantic cache (cosine similarity > 0.95, RAM-only) | Tránh sinh lại câu trả lời cho câu hỏi lặp/diễn đạt lại tương đương — khác exact-match vì chấp nhận biên độ diễn đạt |
| UI | Streamlit | Triển khai nhanh, đủ dùng cho demo |
| API | FastAPI | Tách backend khỏi UI, test độc lập được |
| Đóng gói | Docker Compose (`api` + `ui`); Ollama chạy native trên host | Tránh cấu hình GPU passthrough phức tạp khi container hoá Ollama |

## 4. Quy trình thực hiện

1. **Hybrid search** (`app/hybrid_retriever.py`) — BM25 + dense qua RRF, thay thế dense-only ban đầu.
2. **Reranker hook** (`app/reranker.py`) — wrap `CrossEncoder`, áp dụng sau hybrid search, tắt mặc định (yêu cầu `torch`).
3. **Semantic cache** (`app/semantic_cache.py`) — cache câu trả lời theo tương đương ngữ nghĩa.
4. **Streaming response** (`app/chain.py::stream_answer`, `/chat/stream`) — giảm time-to-first-token.
5. **BM25 corpus cache** — build lại toàn bộ BM25 index tốn kém nếu làm mỗi request, cache cấp module, invalidate sau mỗi lần ingest.
6. **Mở rộng bộ dữ liệu test lên benchmark thật** — tải Zalo AI Challenge 2021 Legal Text Retrieval (~61.068 văn bản luật thật + 793 cặp câu hỏi/nhãn thật, MIT license, `GreenNode/zalo-ai-legal-text-retrieval-vn`, task `ZacLegalTextRetrieval` trong MTEB) qua Hugging Face.
7. **Giới hạn corpus xuống subset 2.000 văn bản** (447 văn bản bắt buộc theo gold set + 1.553 văn bản nhiễu ngẫu nhiên, seed cố định) — ingest full 61k không khả thi trên máy không GPU trong thời gian hợp lý (xem mục lỗi #2).
8. **Đo Recall@4/MRR thật** qua 3 chiến lược (Dense-only / Hybrid / Hybrid+Reranker) trên toàn bộ 793 câu hỏi (`scripts/eval_zalo_recall.py`).
9. **Đo p95 latency thật** qua 3 kịch bản (Baseline / Optimized không reranker / Optimized có reranker) (`scripts/bench_latency.py`).
10. **Rà soát code sau khi có số liệu** — phát hiện và sửa các lỗi runtime phát sinh khi chuẩn bị bật reranker mặc định (mục lỗi #4-6).

## 5. Lỗi gặp phải & cách xử lý

**#1 — Recall@4 thấp bất thường (61.1%) trên gold set case-04.**
Nguyên nhân: câu hỏi test gõ không dấu, tài liệu nguồn có dấu đầy đủ → BM25 tokenize (khớp từ khoá chính xác) không còn gì để khớp.
Sửa: thêm chuẩn hoá bỏ dấu tiếng Việt (`_strip_diacritics`, xử lý riêng "đ"/"Đ" vì NFD không tách được) vào `tokenize()`, áp dụng đồng nhất lúc index lẫn lúc query.
Kết quả: Recall@4 61.1% → 100% trên cùng gold set.

**#2 — Ingest ước tính ~90 giờ cho 61k văn bản.**
Nguyên nhân: `app/dedup.py::find_semantic_duplicates` gọi `embed_query()` từng chunk một (không batch), cộng thêm `store.similarity_search(text,...)` khiến Chroma tự embed lại chính chunk đó lần 2.
Sửa: batch toàn bộ chunk qua `embed_documents()`, dùng `store.similarity_search_by_vector()` tái dùng vector đã tính.
Quyết định kèm theo: chạy subset 2.000 văn bản thay vì full 61k (mục 4, bước 7) do giới hạn thời gian, không phải giới hạn của kỹ thuật dedup sau khi đã sửa.

**#3 — Crash native (access violation 0xC0000005) khi chạy nhiều câu hỏi liên tiếp trên Windows.**
Nguyên nhân: `app/vectorstore.py::get_vectorstore()` tạo mới `HuggingFaceEmbeddings` (load lại BGE-m3 từ đầu) ở mỗi lần gọi `answer()`.
Sửa: cache 1 instance `embeddings`/`vectorstore` dùng chung cho cả process (`_embeddings_cache`/`_vectorstore_cache`), thêm `reset_vectorstore_cache()` để buộc tải lại khi cần. Chỉ bỏ qua cache khi gọi `get_vectorstore(embeddings=...)` tường minh (giữ cách ly cho test dùng `FakeEmbeddings`).

**#4 — Reranker sẽ gây cùng lỗi tải lại model mỗi request (phát hiện khi rà code trước khi bật mặc định).**
Nguyên nhân: `app/chain.py::get_retriever()` tạo `Reranker(settings.reranker_model)` mới ở mỗi lần gọi — `CrossEncoder` (model nặng) bị load lại từ đầu ở mỗi request nếu bật `use_reranker=True`, cùng loại rủi ro với lỗi #3.
Sửa: thêm `_reranker_cache` cấp module, hàm `_get_or_build_reranker()` (cache theo `settings.reranker_model`) và `reset_reranker_cache()`.

**#5 — Test suite phụ thuộc ngầm vào giá trị `USE_RERANKER` trong `.env` máy chạy.**
Nguyên nhân: nhiều test trong `test_chain.py` không chủ động kiểm soát `settings.use_reranker`, ngầm định dựa vào giá trị mặc định `False` trong code — khi `.env` đổi sang `true`, các test này vô tình đi qua nhánh reranker thật (cần `torch`, không có trong môi trường verify) dù không chủ đích test hành vi đó.
Sửa: fixture `_reset_chain_module_caches` (autouse) ép `settings.use_reranker=False` mặc định qua `monkeypatch` cho mọi test; test nào cần `True` tự set riêng trong thân test.

**#6 — Đo TTFT (time-to-first-token) sai do dính chi phí reranker ngoài ý muốn.**
Nguyên nhân: `scripts/bench_latency.py::_measure_ttft()` không kiểm soát `settings.use_reranker` — sau khi `.env` đổi `USE_RERANKER=true`, TTFT bị đo lẫn luôn chi phí reranker (p95 nhảy từ 2.95s lên 13.78s) dù mục đích ban đầu là đo streaming thuần tuý.
Sửa: tham số hoá `use_reranker` rõ ràng trong hàm, đo riêng 2 biến thể (có/không reranker) để so sánh minh bạch.

**#7 — Coverage tài liệu bắt buộc chỉ đạt 446/447 (thiếu 1 file).**
Nguyên nhân: dataset gốc Zalo có 2 corpus-id khác nhau trỏ cùng một nội dung văn bản (trùng lặp 100%) — tầng dedup exact-hash xoá đúng 1 bản trùng, nhưng gold set (`gold_set_zalo.json`) vẫn trỏ tên file bản đã bị xoá.
Sửa: cập nhật `expected_source_file` của 2 cặp qrels liên quan sang tên file còn lại (nội dung giống hệt). Coverage sau sửa: 447/447 (100%).

**#8 — Ở corpus lớn (2.000 văn bản), Hybrid+Cache không còn nhanh hơn rõ rệt so với baseline.**
Quan sát: ở corpus nhỏ (~450 văn bản), kịch bản Hybrid+Cache nhanh hơn baseline 25.7% (p95 6.62s → 4.92s); ở corpus 2.000 văn bản, 2 kịch bản gần như bằng nhau (p95 ~5.09s cả hai).
Nghi vấn (chưa root-cause dứt điểm bằng profiling thật): chi phí build/tra cứu BM25 index tăng theo quy mô corpus, có thể ăn hết phần lợi cache mang lại. Ghi nhận là việc cần điều tra thêm, chưa xử lý.

## 6. Kết quả đo được

**Recall@4/MRR** (793 câu hỏi thật, benchmark Zalo Legal Text Retrieval, corpus 2.000 văn bản luật thật, `scripts/eval_zalo_recall.py`):

| Chiến lược | Recall@4 | Hits | MRR |
|---|---|---|---|
| Dense-only | 94.1% | 746/793 | 0.863 |
| Hybrid (BM25 + dense, RRF) | 96.0% | 761/793 | 0.868 |
| Hybrid + Reranker | 97.6% | 774/793 | 0.904 |

**p95 latency** (`scripts/bench_latency.py`, đo trên máy mục 2):

| Kịch bản | p95 |
|---|---|
| Baseline (hybrid tắt, cache tắt, reranker tắt) | 5.09s |
| Optimized (hybrid bật, cache bật, reranker tắt) | 5.09s |
| Optimized + Reranker (cả 3 bật) | 15.70s |

**Đánh đổi Reranker (chất lượng vs tốc độ) — khuyến nghị theo tình huống, không có lựa chọn thắng tuyệt đối:**

| | Reranker tắt | Reranker bật |
|---|---|---|
| Recall@4 | 96.0% | 97.6% (+1.6 điểm %) |
| MRR | 0.868 | 0.904 (+0.036) |
| p95 latency | 5.09s | 15.70s (~3 lần) |

- Demo trực tiếp/tương tác: tắt reranker (`USE_RERANKER=false`, mặc định hiện tại trong `.env`) — ưu tiên phản hồi nhanh.
- Trích Recall/MRR vào CV: dùng số đã đo qua `eval_zalo_recall.py` (97.6%/0.904) — độc lập với `.env` runtime lúc demo.
- Batch/offline xử lý (không có người chờ real-time): bật reranker — chất lượng cao nhất.

**Semantic dedup thật** trên corpus 2.000 văn bản (cộng dồn qua các batch ingest): 53/6.198 chunk bị loại vì trùng lặp (exact-hash + semantic) = 0.86%.

**Test:** 131 test trong `tests/` pass (không tính `test_streamlit_app.py`, thiếu `streamlit` trong môi trường verify).

---
[← Về index](../case-studies/index.md)
