# Báo cáo: Benchmark nâng cấp phần cứng — RAG Chatbot Simple

Ngày: 2026-07-28 → 2026-07-29. Theo kế hoạch `docs/engineering/plans/2026-07-27-hardware-upgrade-benchmark-design.md` (Phase 1-3; Phase 0 bỏ qua, Phase 4 là chính báo cáo này).

**Lưu ý phạm vi:** không chạy Phase 0 (baseline giữ nguyên config cũ trên máy mới) theo quyết định của người dùng — báo cáo này trình bày số liệu Phase 1 như **cập nhật đo trên máy mới**, không phải phép so sánh "trước/sau" đã cô lập biến máy vs biến model/kiến trúc. Mọi bảng số liệu dưới đây đều trích trực tiếp từ output thật của `scripts/bench_latency.py`/`scripts/eval_zalo_recall.py`/`scripts/eval_llm_judge.py`/`scripts/profile_bm25.py` chạy trên máy này — không suy diễn/ước tính. Mục nào chưa có số liệu thật thì bỏ qua, không đoán.

## Tóm tắt

| Việc | Kết quả |
|---|---|
| GPU-accelerate embedding/reranker | Hoạt động, tăng tốc thật ~2.3-7.7x tuỳ bước (mục 4) — không tự tin kết luận cho round-trip qua LLM vì lẫn biến model (mục 3) |
| Hiệu chỉnh `reranker_gate_threshold` | **Không áp dụng** — dữ liệu thật cho thấy cơ chế gate chậm hơn ~4.2x mà không cải thiện recall (mục 5) |
| Root-cause lỗi #8 (BM25 ăn lợi ích cache) | **Xác nhận** — lookup cost tăng 8.6x trong khi corpus chỉ tăng 4.86x, super-linear (mục 6) |
| Scale corpus 2k→10k | Recall@4 giảm 4.4-6.3 điểm % ở mọi chiến lược — trả lời đúng câu hỏi kế hoạch đặt ra (mục 7.1) |
| So sánh LLM 7B vs 14B | **Giữ 7B** — 14B không tốt hơn về chất lượng, chậm hơn 2.8-4.2 lần (mục 8) |
| `.env.example` | Không đổi — không có config mới nào chứng minh được tốt hơn bằng dữ liệu thật |

## 1. Cấu hình máy

| | Giá trị đo được |
|---|---|
| CPU | Intel i5-12400F |
| GPU | NVIDIA GeForce RTX 3050 (6144 MiB VRAM, `nvidia-smi`) |
| RAM | 31.8 GB |
| Driver/CUDA | Driver 591.86, CUDA runtime tối đa hỗ trợ 13.1 |
| torch | `2.13.0+cu130` (cài qua `pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130`, thay bản `2.13.0+cpu` mặc định khi `pip install -r requirements/base.txt`) |
| Ollama | Xác nhận offload GPU qua `ollama ps` lúc generate: **84% GPU / 16% CPU** cho `qwen2.5:7b-instruct` (VRAM 6GB không đủ chứa 100% model + context) |

## 2. Thay đổi code (Phase 1, mục 1)

- `app/device.py` (mới): `resolve_device()` — trả về `"cuda"` nếu `torch.cuda.is_available()`, ngược lại `"cpu"`. Tách riêng 1 điểm duy nhất để mock trong test, tránh gọi `torch.cuda.is_available()` rải rác.
- `app/vectorstore.py::get_embeddings()`: truyền `model_kwargs={"device": resolve_device()}` vào `HuggingFaceEmbeddings`.
- `app/reranker.py::Reranker._get_model()`: truyền `device=resolve_device()` vào `CrossEncoder`.
- Test mới/cập nhật: `tests/test_vectorstore.py` (2 test device selection), `tests/test_reranker.py` (1 test device selection qua mock `CrossEncoder`).
- `pytest` tại thời điểm Phase 1: **153 passed, 4 skipped, 1 deselected** (`tests/test_dept_classifier.py::test_classifier_predicts_correct_department_for_every_real_file` — cần `data/raw/{hr,finance,legal,engineering}/`, dữ liệu mẫu case-study bị gitignore, không có trên máy clone mới; không liên quan thay đổi CUDA, ghi nhận là giới hạn môi trường có sẵn, không sửa trong phạm vi báo cáo này). **Số test hiện hành: xem mục 11** (160 passed, 4 skipped) — con số 153 ở đây giữ nguyên vì gắn với thời điểm Phase 1.

## 3. `bench_latency.py` (round-trip retrieval + generation qua Ollama thật) — corpus ~2.000 văn bản

18 câu hỏi (`tests/fixtures/case04_large_doc/gold_set.json`), model `qwen2.5:7b-instruct`, **corpus 1.991 văn bản / 5.948 chunk** (trước khi scale lên 10k ở mục 7 — số liệu dưới đây chính là cột "~2k" của bảng mục 7.2).

| Kịch bản | p50 | p95 |
|---|---|---|
| A. Baseline (hybrid/cache/reranker tắt) | 4.79s | 6.64s |
| B. Optimized (hybrid+cache bật, reranker tắt) | 4.52s | 6.38s |
| C. Optimized + Reranker | 12.71s | 16.52s |

**Không so sánh trực tiếp được với số liệu cũ trong `retrieval-serving-optimization-report.md` mục 6** (Baseline 5.09s / Optimized 5.09s / Optimized+Reranker 15.70s): báo cáo cũ đo bằng `qwen2.5:3b-instruct` (máy cũ không có GPU, phải hạ từ 7B), còn số liệu trên đo bằng `qwen2.5:7b-instruct` (model lớn hơn) chạy offload GPU một phần (84%/16%, VRAM 6GB không đủ chứa hết 7B). Model và device đổi cùng lúc nên **không tách bạch được** phần chênh lệch do máy mạnh hơn với phần do đổi model — không kết luận "GPU nhanh/chậm hơn CPU" từ bảng này. Không chạy thêm biến thể cô lập (3B/GPU hoặc 7B/CPU-only) theo quyết định của người dùng.

## 4. `eval_zalo_recall.py` (chỉ retrieval — embedding + BM25 + reranker, không qua LLM)

Cùng corpus 1.991 văn bản, cùng 793 câu hỏi thật, cùng model embedding/reranker với lần chạy CPU trước đó (`retrieval-serving-optimization-report.md` mục 8) — **chỉ đổi CPU→GPU**, đây là phép so sánh cô lập được đúng biến device.

| Chiến lược | Recall@4 | MRR | Thời gian (GPU) | Thời gian (CPU, đo trước đó) | Speedup |
|---|---|---|---|---|---|
| 1. Dense-only | 93.6% (742/793) | 0.859 | 17.0s | 66.9s | ~3.9x |
| 2. Hybrid (BM25+dense, RRF) | 95.5% (757/793) | 0.866 | 36.8s | 83.3s | ~2.3x |
| 3. Hybrid + Reranker | 97.7% (775/793) | 0.906 | 1254.9s (~20.9 phút) | 9707.1s (~2h42m) | **~7.7x** |

Recall/MRR lệch trong khoảng ±0.3 điểm % so với lần chạy CPU (740→742, 757→757, 775→775) — chênh lệch nhỏ, không đổi kết luận, không phải do GPU làm giảm chất lượng.

## 5. Hiệu chỉnh `reranker_gate_threshold` — KHÔNG áp dụng, ghi nhận phát hiện

Đo trên **corpus 1.991 văn bản** (cùng quy mô với mục 4, để so trực tiếp được với dòng "Hybrid + Reranker" ở đó). Kế hoạch đề ra quét threshold 0.60→0.85 (bước 0.05, 6 mức) để chọn giá trị mặc định mới. Thực tế:

| Chiến lược | Recall@4 | MRR | Thời gian |
|---|---|---|---|
| 3. Hybrid + Reranker (luôn rerank, không gate) | 97.7% (775/793) | 0.906 | 1254.9s |
| 4. Gated (threshold=0.60) | 97.6% (774/793) | 0.902 | **5271.7s (~87.9 phút)** |

Threshold=0.60 **chậm hơn ~4.2 lần** so với luôn-rerank, trong khi Recall/MRR gần như không đổi (774 vs 775 hit) — dấu hiệu rõ ràng cho thấy **hầu như không câu hỏi nào đạt ngưỡng confidence 0.60** nên gate không bỏ qua rerank được cho câu nào đáng kể, cộng thêm chi phí tính `dense_search_with_scores()` riêng mỗi câu (một lượt embed+query Chroma bổ sung) khiến tổng thời gian tăng thay vì giảm.

**Root-cause đã xác minh được (2026-07-29, từ chính output `pytest`):** `Chroma.similarity_search_with_relevance_scores()` in cảnh báo `UserWarning: Relevance scores must be between 0 and 1, got ... -0.41421356237309537` (thấy ở `tests/test_chain.py::test_get_retriever_still_reranks_when_dense_confidence_below_threshold` và `tests/test_hybrid_retriever.py::test_dense_search_with_scores_ranks_more_similar_doc_higher`). Con số này **không ngẫu nhiên**: `-0.41421356237309537` chính xác bằng `1 − √2`. Đó là dấu hiệu điểm relevance được tính theo dạng `1 − khoảng_cách_L2`, mà với 2 vector đơn vị trực giao (hoàn toàn không liên quan) thì khoảng cách L2 = `√2` ≈ 1.414 → relevance = `−0.414`.

Hệ quả: thang điểm này **không phải cosine similarity chuẩn hoá về [0,1]** như tên gọi `relevance score` gợi ý — nó chạy trong khoảng khoảng `[−0.41, 1]` và bị nén mạnh về phía dưới với các cặp câu hỏi/tài liệu chỉ liên quan vừa phải (trường hợp phổ biến nhất trong thực tế). Một ngưỡng cố định `0.60` do đó gần như không bao giờ đạt được, đúng như số liệu bảng trên cho thấy (gate hầu như không bỏ qua được lần rerank nào). Đây là lời giải thích đầy đủ cho việc cơ chế gate thất bại, không còn là nghi vấn.

Bài học rút ra cho thiết kế: **không đặt ngưỡng cố định lên một thang điểm mà mình chưa kiểm chứng miền giá trị thật.** Nếu vẫn muốn dùng gate, phải hoặc chuẩn hoá lại điểm về [0,1] trước, hoặc đặt ngưỡng theo phân vị (percentile) đo từ dữ liệu thật thay vì một hằng số chọn bằng trực giác.

**Quyết định:** dừng sweep sau mức 0.60 (5 mức còn lại ước tính tốn thêm ~7-8 giờ theo tốc độ quan sát được, người dùng chọn dừng thay vì tiếp tục). **Giữ nguyên `reranker_gate_threshold=None`** (mặc định cũ, luôn rerank khi `use_reranker=True`) — không đặt giá trị mặc định mới vì không có ngưỡng nào trong dữ liệu thật cho thấy cải thiện latency mà không giảm chất lượng. Không cập nhật `.env.example` (field này vốn không xuất hiện ở đó, chỉ có default `None` trong `app/config.py`, giữ nguyên).

## 6. Profiling chi phí BM25 (root-cause lỗi #8) — đo ở cả 2 quy mô corpus

Script mới `scripts/profile_bm25.py` — đo riêng chi phí BUILD (`build_bm25_corpus()`, quét toàn bộ Chroma) và LOOKUP (`bm25_search()` trên từng câu hỏi, 50 câu hỏi thật từ gold set Zalo).

| Corpus | Số chunk | Build time | Lookup TB/câu | Tokenize TB/câu |
|---|---|---|---|---|
| 1.991 văn bản | 5.948 | 1.314s | 16.79ms | ~0.00ms (không đáng kể) |
| 9.955 văn bản (Phase 2) | 28.882 | 3.659s | 144.35ms | ~0.02ms |

Số chunk tăng **4.86 lần** (5.948→28.882), nhưng lookup time tăng **8.60 lần** (16.79ms→144.35ms) — tăng **nhanh hơn tuyến tính** so với quy mô corpus, còn build time chỉ tăng 2.78 lần (dưới tuyến tính, có phần chi phí cố định không phụ thuộc corpus size). Đây là bằng chứng thật, đo trực tiếp bằng `scripts/profile_bm25.py`, **xác nhận rõ giả thuyết root-cause lỗi #8**: `BM25Okapi.get_scores()` (thư viện `rank_bm25`) là linear scan trên toàn bộ corpus mỗi lần gọi, không có cấu trúc chỉ mục xấp xỉ (ANN) như Chroma HNSW — chi phí lookup không chỉ tăng theo corpus size mà còn tệ hơn tuyến tính, nên càng scale corpus lớn, BM25 càng "ăn" nhiều thời gian tương đối so với phần dense retrieval (vốn gần như không đổi nhờ HNSW).

**Chưa thêm persist/cache BM25 ra đĩa** — persist ra đĩa chỉ tiết kiệm được chi phí BUILD (vốn đã rẻ, 3.7s), không giải quyết được chi phí LOOKUP (nguồn gốc thật của vấn đề, do thuật toán linear-scan chứ không phải do phải build lại). Muốn giải quyết triệt để cần thay `BM25Okapi` bằng backend có chỉ mục thật (vd Elasticsearch/Whoosh/`bm25s` với top-k pruning) — nằm ngoài phạm vi báo cáo này, ghi nhận là khuyến nghị kỹ thuật cho tương lai nếu corpus tiếp tục scale lớn hơn 10k.

## 7. Phase 2 — Scale corpus lên 10.000 văn bản

Mở rộng corpus qua `fetch_zalo_legal_corpus.py --subset-size 10000` (incremental — giữ nguyên 1.991 văn bản đã ingest, chỉ tải/ghi thêm phần thiếu). Kết quả tải: **9.955/10.000 văn bản** (vài văn bản rỗng bị bỏ qua, cùng cơ chế lọc như lần trước). Ingest 7.964 văn bản mới bằng batch 500 file/lần (GPU) — **9.956 file trong manifest**, **28.882 chunk tổng cộng** trong ChromaDB (tăng từ 5.948 chunk ở quy mô 1.991 văn bản), `chroma_db` tăng từ 57MB lên **273MB**.

### 7.1 — Recall@4/MRR: 2.000 vs 10.000 văn bản (cùng máy, cùng GPU, cùng 793 câu hỏi — chỉ đổi quy mô corpus)

| Chiến lược | Recall@4 (~2k) | Recall@4 (~10k) | MRR (~2k) | MRR (~10k) | Thời gian (~2k) | Thời gian (~10k) |
|---|---|---|---|---|---|---|
| 1. Dense-only | 93.6% (742/793) | 87.3% (692/793) | 0.859 | 0.774 | 17.0s | 17.3s |
| 2. Hybrid (BM25+dense, RRF) | 95.5% (757/793) | 89.7% (711/793) | 0.866 | 0.781 | 36.8s | 154.5s |
| 3. Hybrid + Reranker | 97.7% (775/793) | 93.3% (740/793) | 0.906 | 0.843 | 1254.9s | 912.7s |

**Trả lời câu hỏi đặt ra trong kế hoạch gốc ("accuracy có giảm khi corpus lớn hơn không?"): CÓ, giảm rõ rệt** — cả 3 chiến lược đều mất 4.4-6.3 điểm % Recall@4 khi corpus tăng từ ~2k lên ~10k văn bản (Dense-only −6.3, Hybrid −5.8, Hybrid+Reranker −4.4 điểm %; nhiều "văn bản nhiễu" hơn khiến bài toán tìm đúng văn bản khó hơn). Hybrid+Reranker vẫn là chiến lược tốt nhất ở cả 2 quy mô (không đổi thứ hạng xếp loại giữa 3 chiến lược), và **khoảng cách so với Dense-only còn nới rộng khi corpus lớn hơn** (2k: 97.7−93.6 = 4.1 điểm %; 10k: 93.3−87.3 = 6.0 điểm %) — tức corpus càng lớn, hybrid+rerank càng đáng giá, kết luận mạnh hơn so với khi chỉ có dữ liệu ở quy mô 2k.

Thời gian chiến lược 2 (Hybrid) tăng ~4.2 lần (36.8s→154.5s) — khớp với phát hiện BM25 lookup tăng nhanh hơn tuyến tính ở mục 6. Thời gian chiến lược 3 (Hybrid+Reranker) lại **giảm** (1254.9s→912.7s) dù corpus lớn hơn — quan sát thật, chưa root-cause được bằng profiling riêng (có thể do biến động GPU giữa 2 lần chạy, vd nhiệt độ/xung nhịp, không phải do thuật toán) — ghi nhận là hiện tượng chưa giải thích, không suy diễn nguyên nhân chắc chắn.

### 7.2 — p95 latency (round-trip qua Ollama): 2.000 vs 10.000 văn bản

18 câu hỏi (`tests/fixtures/case04_large_doc/gold_set.json`), cùng máy/model `qwen2.5:7b-instruct`, chỉ đổi corpus scale.

| Kịch bản | p95 (~2k) | p95 (~10k) |
|---|---|---|
| A. Baseline (hybrid/cache/reranker tắt) | 6.64s | 10.52s |
| B. Optimized (hybrid+cache bật) | 6.38s | 8.30s |
| C. Optimized + Reranker | 16.52s | 17.37s |

**Lưu ý quan trọng về độ tin cậy của bảng này:** mẫu chỉ có 18 câu hỏi — p95 trên mẫu nhỏ như vậy gần như là giá trị lớn nhất/gần lớn nhất trong 18 giá trị, rất nhạy với phương sai ngẫu nhiên của thời gian sinh câu trả lời (câu hỏi nào ra câu trả lời dài hơn thì mất lâu hơn, không liên quan corpus size). Kịch bản A (baseline) không dùng BM25/hybrid nên về lý thuyết p95 không nên tăng theo corpus size (Chroma dense search vẫn O(log n)) — mức tăng 6.64s→10.52s quan sát được nhiều khả năng là nhiễu do cỡ mẫu nhỏ, không phải hiệu ứng thật của corpus scale. Không đủ dữ liệu (cần mẫu câu hỏi lớn hơn) để kết luận chắc chắn corpus 10k làm chậm p95 round-trip — chỉ ghi nhận số đo được, không suy diễn thêm.

## 8. Phase 3 — So sánh LLM 7B vs 14B

### 8.1 — p95 latency (`bench_latency.py`, 18 câu hỏi, corpus 10k, cùng máy)

Ollama offload GPU/CPU (`ollama ps` lúc generate): 7B = 84%/16% GPU/CPU; **14B = 43%/57% GPU/CPU** (VRAM 6GB không đủ chứa 14B, phần lớn phải chạy CPU).

| Kịch bản | p95 (7B) | p95 (14B) | Chênh lệch |
|---|---|---|---|
| A. Baseline | 10.52s | 36.49s | ~3.5x |
| B. Optimized | 8.30s | 35.23s | ~4.2x |
| C. Optimized + Reranker | 17.37s | 50.33s | ~2.9x |

Cả 3 kịch bản đều vượt ngưỡng ">2x so với 7B" mà kế hoạch gốc đặt ra làm tiêu chí fallback — cần xem chất lượng câu trả lời (mục 8.2) có bù lại được mức tăng latency này không.

### 8.2 — Chất lượng câu trả lời (LLM-as-Judge, `scripts/eval_llm_judge.py`)

Script mới, đánh giá kiểu RAGAS-lite qua LLM judge chạy local (không dùng API trả phí ngoài): **faithfulness** (câu trả lời có bám sát context retrieve được không, judge trả lời có/không) và **answer relevance** (thang điểm 1-5, câu trả lời có đúng trọng tâm câu hỏi không). Judge model cố định `qwen2.5:7b-instruct` cho cả 2 lần chạy (chỉ đổi generator model) — 50 câu hỏi thật lấy từ gold set Zalo, corpus 10k.

| Generator model | Faithfulness | Answer relevance (1-5) | Thời gian (50 câu, 3 lệnh gọi LLM/câu) |
|---|---|---|---|
| `qwen2.5:7b-instruct` | 83.0% (39/47, 3 câu judge không parse được) | 4.02 | 1176.0s (~19.6 phút) |
| `qwen2.5:14b-instruct` | 82.2% (37/45, 5 câu judge không parse được) | 3.90 | 3260.7s (~54.3 phút) |

Số gốc: `scripts/quality_fixtures/_llm_judge_summary.json` (`faithfulness_rate` 0.8298 / 0.8222, `avg_relevance` 4.02 / 3.90).

**Giới hạn phải nêu rõ của phép đo này — `judge model` trùng với một trong hai `generator model`.** Judge cố định là `qwen2.5:7b-instruct`, tức cũng chính là 1 trong 2 model đang được chấm. Đây là điều kiện dễ sinh *self-preference bias* (LLM có xu hướng chấm cao hơn cho output do chính model đó sinh ra — hiện tượng đã được ghi nhận trong literature về LLM-as-judge). Giữ judge cố định là lựa chọn đúng để 2 lần chấm so sánh được với nhau, nhưng hệ quả là **không thể loại trừ khả năng 7B được ưu ái**. Cộng thêm cỡ mẫu nhỏ (47 và 45 câu parse được) và chênh lệch rất nhỏ (0.8 điểm % faithfulness, 0.12 điểm relevance), bảng này **chỉ đủ để kết luận "không quan sát thấy 14B vượt trội về chất lượng", KHÔNG đủ để kết luận "7B tốt hơn 14B"**. Muốn kết luận chắc về chất lượng cần judge độc lập với cả 2 generator (vd model thứ 3) và cỡ mẫu lớn hơn — chưa thực hiện, ghi nhận là hạn chế.

### 8.3 — Kết luận Phase 3: giữ `qwen2.5:7b-instruct` làm default

14B **không cho thấy cải thiện chất lượng nào quan sát được** — faithfulness và relevance đều thấp hơn một chút, nhưng chênh lệch nằm trong biên độ nhiễu và phép đo có giới hạn self-preference bias đã nêu ở mục 8.2, nên phần chất lượng chỉ đủ nói "không thấy 14B vượt trội", không đủ nói "7B tốt hơn". **Bằng chứng quyết định nằm ở latency, không phụ thuộc judge:** 14B **chậm hơn 2.8-4.2 lần** tuỳ phép đo (p95 latency mục 8.1: 2.9-4.2x — đo bằng đồng hồ, độc lập hoàn toàn với LLM-judge; thời gian chạy LLM-judge mục 8.2: ~2.8x). Nói cách khác, kết luận giữ 7B đứng vững ngay cả khi bỏ hẳn bảng chất lượng đi: chi phí tăng 3-4 lần mà không có lợi ích chất lượng nào chứng minh được. Đúng tiêu chí fallback đã đặt ra trong kế hoạch gốc ("nếu p95 vượt >2x so với 7B mà không có lợi ích chất lượng tương xứng, ghi nhận 14B là thử nghiệm, không khuyến nghị production, giữ 7B làm default"): **14B ghi nhận là thử nghiệm, không khuyến nghị production trên phần cứng này (VRAM 6GB, chỉ offload được 43% GPU cho 14B so với 84% cho 7B)**. Giữ nguyên `OLLAMA_MODEL=qwen2.5:7b-instruct` làm default trong `.env.example` — không cần thay đổi.

## 9. Lỗi/trở ngại gặp phải trong quá trình thực hiện (không tô hồng)

**#1 — `store.add_documents()` crash khi ingest corpus lớn 1 lượt.** Lỗi: `ValueError: Batch size 5948 exceeds maximum batch size 5461` — `langchain_chroma` gọi thẳng `_collection.upsert()` không tự chia batch (khác `update_documents()` của cùng thư viện, có sẵn logic `create_batches()`). Sửa: `app/ingest.py` tự chia `chunks` thành các lô theo `store._collection._client.get_max_batch_size()` trước khi gọi `add_documents()` từng lô.

**#2 — `UnicodeEncodeError` khi in tiếng Việt có dấu trên console Windows.** Console Windows mặc định dùng codepage `cp1252` (không phải UTF-8), crash ngay khi `print()` gặp ký tự như "Đã" dù chạy qua pipe/redirect. Sửa: `sys.stdout.reconfigure(encoding="utf-8")` ở đầu `if __name__ == "__main__":` của `app/ingest.py`.

**#3 — `pip install torch` mặc định cài bản CPU-only dù máy có GPU.** `requirements/base.txt` không ghim CUDA build, nên `pip install -r requirements/base.txt` trên Windows kéo về `torch==2.13.0+cpu`. Sửa: cài lại bằng `pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130` — phải dò thủ công vì index CUDA khác nhau (cu124/cu126/cu128/cu129/cu130) chỉ có 1 số phiên bản torch nhất định, không phải index nào cũng có bản khớp `2.13.0`.

**#4 — Thiếu Microsoft Visual C++ Redistributable gây crash load DLL của torch.** `OSError: [WinError 126] The specified module could not be found. Error loading ...\torch\lib\c10.dll` — máy chưa từng cài VC++ Redistributable. Sửa: cài qua `winget install Microsoft.VCRedist.2015+.x64`.

**#5 — Docker Desktop không khởi động được do thiếu WSL2.** Máy mới chưa bật tính năng Windows Subsystem for Linux. Sửa: `wsl --install` (cần quyền admin, ngoài khả năng của môi trường chạy lệnh không có quyền nâng cao) + restart máy.

**#6 — Ước tính thời gian ban đầu sai lệch nhiều so với thực tế.** Ước tính ingest 2.000 văn bản "2-3 phút/batch 200 file" dựa trên mẫu quá nhỏ (3 batch đầu) — thực tế mỗi batch mất 12-30 phút do chi phí semantic dedup + tải model. Rút kinh nghiệm: không ngoại suy tốc độ từ 1-2 điểm dữ liệu đầu, đo thêm và báo cáo lại khi có sai lệch thay vì giữ nguyên ước tính cũ.

**#7 — Theo dõi tiến trình nền bị mất dấu do gián đoạn phiên.** Task chạy `eval_llm_judge.py` cho model 14B bị hệ thống báo "stopped/không tìm thấy completion record" sau khi phiên bị gián đoạn, nhưng tiến trình OS thực tế vẫn sống và tiếp tục chạy độc lập (xác nhận qua `nvidia-smi` GPU 96% + checkpoint file vẫn tăng). Xử lý: kiểm tra bằng chứng thực tế (checkpoint, GPU utilization) trước khi kết luận tiến trình đã chết và khởi động lại — tránh lãng phí phần đã chạy xong.

## 10. Hạn chế của báo cáo này

- Không cô lập được biến "máy mạnh hơn" khỏi biến "đổi model/kiến trúc" cho các số liệu `bench_latency.py` (mục 3, 8.1) — xem ghi chú phạm vi ở đầu báo cáo.
- Mẫu 18 câu hỏi cho `bench_latency.py` khá nhỏ, p95 nhạy với nhiễu (mục 7.2).
- **LLM-judge (mục 8.2) dùng judge trùng với một trong hai generator** (`qwen2.5:7b-instruct`) — không loại trừ được self-preference bias; cỡ mẫu 45-47 câu và chênh lệch <1 điểm % nên phần chất lượng chỉ mang tính tham khảo, kết luận Phase 3 dựa chủ yếu vào latency.
- Chưa root-cause được hiện tượng Hybrid+Reranker nhanh hơn ở corpus 10k so với 2k (mục 7.1) — ghi nhận, không suy diễn. Cách kiểm chứng rẻ nhất nếu muốn khép lại: chạy lại đúng kịch bản đó ở corpus 2k một lần nữa trên máy hiện tại, nếu ra ~900s thì con số 1254.9s cũ chỉ là biến động GPU giữa các lần chạy.
- Chưa thực hiện: Phase 0 (baseline cô lập biến), migrate BM25 sang backend có chỉ mục ngược (inverted index) thật, LLM-judge với judge độc lập cả 2 generator.

## 11. Trạng thái test

Trạng thái hiện hành (2026-07-29, chạy trên máy có đủ dependency): **160 passed, 4 skipped, 0 failed** (28.64s). Con số 153 ở mục 2 gắn với thời điểm Phase 1, giữ nguyên để phản ánh đúng mốc thời gian, không sửa lùi.

Ngoài phạm vi kế hoạch benchmark này, có một nhóm thay đổi riêng về **an toàn khi ingest song song với serving** — `clear_semantic_cache()` trong `app/chain.py`, endpoint `POST /admin/reindex` trong `app/api.py`, đảo thứ tự thêm-mới-trước/xoá-cũ-sau trong `app/ingest.py` — kèm 6 test mới trong `tests/test_chain.py`, `tests/test_api.py`, `tests/test_ingest.py`. Không thuộc phạm vi báo cáo này, ghi nhận ở đây để người đọc không nhầm số test giữa các mốc.

Cảnh báo còn tồn tại trong output `pytest` (đã biết, không phải lỗi mới): `StarletteDeprecationWarning` về `httpx` trong `fastapi.testclient`, `PydanticDeprecatedSince211` về `model_fields` từ `chromadb` — cả hai đến từ thư viện bên thứ ba, không từ code project. Riêng `UserWarning: Relevance scores must be between 0 and 1` là tín hiệu có ý nghĩa kỹ thuật thật, đã phân tích ở mục 5.

## 12. Tóm tắt ngắn dùng cho CV/phỏng vấn

> Xây dựng RAG chatbot hỏi-đáp tài liệu chạy hoàn toàn local (LangChain + ChromaDB + Ollama + FastAPI/Streamlit, Docker). Đánh giá chất lượng truy hồi trên benchmark thật Zalo AI Challenge 2021 Legal Text Retrieval (793 câu hỏi, corpus tới 10.000 văn bản luật): hybrid search BM25+dense qua Reciprocal Rank Fusion kết hợp cross-encoder reranker đạt Recall@4 97.7% / MRR 0.906 ở corpus 2.000 văn bản và 93.3% / 0.843 ở corpus 10.000 văn bản, cao hơn dense-only lần lượt 4.1 và 6.0 điểm % — chứng minh lợi ích của hybrid+rerank tăng theo quy mô corpus. Tối ưu hoá bằng GPU (CUDA) rút thời gian đánh giá toàn bộ pipeline từ 2 giờ 42 phút xuống 21 phút (~7.7x). Đo và root-cause được nút cổ chai hiệu năng của BM25 (chi phí lookup tăng 8.6x khi corpus tăng 4.86x do linear scan không có inverted index), đồng thời bác bỏ bằng dữ liệu hai giả thuyết tối ưu ban đầu (confidence-gated reranker chậm hơn 4.2x mà không cải thiện recall; LLM 14B chậm hơn 2.9-4.2x mà không cho thấy chất lượng tốt hơn) — giữ cấu hình đơn giản hơn thay vì thêm độ phức tạp không chứng minh được lợi ích.

---
[← Về index](../case-studies/index.md)
