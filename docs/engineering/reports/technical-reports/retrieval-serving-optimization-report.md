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

**Test:** 155 test trong `tests/` pass (không tính `test_streamlit_app.py`, thiếu `streamlit` trong môi trường verify) — tăng từ 131 sau khi thêm mục 7 bên dưới.

## 7. Bảo mật & tối ưu bổ sung (2026-07-25)

Sau khi có số liệu Recall/MRR/p95 ở mục 6, rà soát riêng 2 rủi ro chưa xử lý (xem `risk-assessment-report.md` mục 4): prompt injection gián tiếp qua tài liệu ingest và tốc độ khi luôn bật reranker.

**7.1 — Injection + PII guard (bảo mật, OWASP LLM01).**
Thêm 2 module rule-based theo đúng khuôn mẫu `title_mismatch.py`/`dir_mismatch.py` (flag-only lúc ingest, không tự động chặn — chặn nhầm 1 tài liệu hợp lệ tốn hơn bỏ sót 1 cảnh báo):
- `app/injection_guard.py`: quét pattern chỉ thị ẩn ("bỏ qua hướng dẫn trước", "hãy đóng vai...", "tiết lộ system prompt" — cả tiếng Việt lẫn tiếng Anh) trên mọi tài liệu lúc `ingest()`, ghi `.injection_flags.json`.
- `app/pii_guard.py`: quét email/SĐT Việt Nam/CCCD-CMND — số CCCD/CMND chỉ flag khi có từ khoá ngữ cảnh đi kèm (tránh nhầm với số hiệu nghị định/văn bản pháp lý, vốn cũng là chuỗi số dài). Giá trị khớp được **mask trước khi ghi log** (`_mask()`: giữ 2 ký tự đầu/cuối, giữa thay `*`) — tự bản thân file flag không được phép chứa PII thô, nếu không sẽ tạo ra một điểm rò rỉ mới ngay trong cơ chế phòng chống rò rỉ.
- `app/chain.py::PROMPT` bọc context trong `<context>...</context>` kèm chỉ dẫn rõ ràng: nội dung bên trong là dữ liệu tham khảo thô, không phải chỉ thị, không được thực thi.
- Verify: 18 test mới (`tests/test_injection_guard.py`, `tests/test_pii_guard.py`), bao gồm quét toàn bộ corpus thật trong `data/raw/` xác nhận 0 false-positive trước khi tin tưởng cơ chế.
- Giới hạn: đây là 1 lớp phòng thủ, không triệt để — pattern-based detection né được bằng diễn đạt khéo léo, phòng thủ cấp prompt là giới hạn đã biết của LLM hiện tại. Xem đánh giá đầy đủ ở `risk-assessment-report.md` mục 4.

**7.2 — Confidence-gated reranker (giảm chi phí latency khi bật reranker).**
Vấn đề: mục 6 đo được bật reranker luôn tăng p95 gấp ~3 lần (5.09s → 15.70s) dù dense retrieval nhiều lúc đã đủ tin cậy, không cần rerank lại.
Giải pháp: `app/hybrid_retriever.py::dense_search_with_scores()` (hàm mới, tách khỏi `dense_search()` — RRF cố tình chỉ dùng thứ hạng, không dùng điểm thô, nên 2 đường này tách biệt có chủ đích) trả về điểm confidence dense retrieval top-1. `app/chain.py::get_retriever()` thêm bước gate: nếu `settings.reranker_gate_threshold` được đặt (mặc định `None` = giữ nguyên hành vi cũ) và confidence dense ≥ ngưỡng, bỏ qua reranker, dùng thẳng kết quả hybrid; ngược lại (hoặc store không hỗ trợ trả điểm) vẫn rerank như cũ — an toàn hơn là đoán mù khi thiếu tín hiệu.
Verify: 4 test mới trong `tests/test_chain.py` (ngưỡng `None` giữ hành vi cũ; confidence cao bỏ qua reranker; confidence thấp vẫn rerank; store không hỗ trợ điểm thì fallback an toàn về luôn rerank) + 2 test cho `dense_search_with_scores()` trong `tests/test_hybrid_retriever.py`.
**Chưa xong:** ngưỡng cụ thể (đề xuất ban đầu 0.65-0.78) chưa được hiệu chỉnh bằng dữ liệu Recall/MRR thật — cần chạy lại `scripts/eval_zalo_recall.py --restart` với gate bật trên máy có Ollama/BGE-m3/reranker thật trước khi đặt ngưỡng mặc định trong `.env` production.

**Không làm (theo yêu cầu, chỉ ghi nhận là khuyến nghị):** Parent-Document Retriever + table/FAQ parser cho vấn đề chunking cắt ngang bảng — chưa có bằng chứng thật (ticket/gold-set) trên project này cho thấy đây là vấn đề đang xảy ra, và việc migrate VectorDB (Qdrant/Milvus) khi scale — corpus hiện tại (2.000 văn bản) còn xa ngưỡng cần thiết.

## 8. Tái lập kết quả trên máy khác (2026-07-28)

Chạy lại toàn bộ pipeline (`fetch_zalo_legal_corpus.py --subset-size 2000` → `app.ingest` → `eval_zalo_recall.py`) trên một máy Windows khác (máy mới của người dùng, CPU-only, không GPU) để kiểm tra khả năng tái lập của số liệu ở mục 6. Corpus tải lại được **1.991/2.000 văn bản** (vài văn bản rỗng bị bỏ qua khi ghi — cùng cơ chế lọc `_write_doc()` bỏ text rỗng như lần chạy gốc), 5.948 chunk sau dedup.

| Chiến lược | Recall@4 (gốc, mục 6) | Recall@4 (tái lập) | MRR (gốc) | MRR (tái lập) |
|---|---|---|---|---|
| Dense-only | 94.1% (746/793) | 93.3% (740/793) | 0.863 | 0.858 |
| Hybrid (BM25 + dense, RRF) | 96.0% (761/793) | 95.5% (757/793) | 0.868 | 0.867 |
| Hybrid + Reranker | 97.6% (774/793) | 97.7% (775/793) | 0.904 | 0.906 |

Nhận xét: số liệu tái lập lệch trong khoảng ±0.8 điểm % so với bản gốc — chênh lệch nhỏ, hợp lý do khác biệt máy/phiên bản thư viện (không chạy lại được `--restart` với cùng seed dedup ngẫu nhiên tuyệt đối), không có chiến lược nào đảo thứ hạng xếp loại. Kết luận ở mục 6 (Hybrid+Reranker tốt nhất, đánh đổi latency ~3 lần) vẫn đúng trên máy khác.

**Thời gian chạy `eval_zalo_recall.py` trên máy này (CPU-only, không GPU, không phản ánh p95 latency runtime ở mục 6 vốn đo trên máy khác):** Dense-only 66.9s, Hybrid 83.3s — nhưng Hybrid+Reranker mất **~2 giờ 42 phút** (9.707s) cho 793 câu, tức trung bình ~12.2s/câu chỉ riêng bước rerank tuần tự từng câu hỏi trong vòng lặp eval (không phải p95 phục vụ 1 câu hỏi qua API — số đó vẫn là 15.70s/câu ở mục 6). Chênh lệch lớn giữa 2 lần chạy (không có GPU trên cả 2 máy) cho thấy hiệu năng CPU đơn nhân/đa nhân giữa các máy "mạnh hơn" trên giấy tờ không nhất thiết tịnh tiến với tốc độ suy luận cross-encoder — cần benchmark riêng nếu định dùng reranker mặc định ở môi trường mới, không giả định.

---
[← Về index](../case-studies/index.md)
