# Thiết kế: Benchmark nâng cấp phần cứng — RAG Chatbot Simple

Ngày: 2026-07-27.

## 1. Bối cảnh & mục tiêu

Báo cáo `retrieval-serving-optimization-report.md` (2026-07-23→25) đo toàn bộ số liệu Recall/MRR/p95 trên máy không có GPU (i5-11400H, RAM 15.7GB), buộc phải hạ LLM xuống `qwen2.5:3b-instruct` và chạy embedding/reranker CPU-only. Report đó và `risk-assessment-report.md` để lại một số việc ghi rõ "chưa làm được vì giới hạn máy": hiệu chỉnh `reranker_gate_threshold` bằng dữ liệu thật, root-cause chi phí BM25 ở corpus lớn (lỗi #8), và không thử LLM lớn hơn 3B.

Máy hiện tại (i5-12400F, RTX 3050 6GB, RAM 32GB) đủ tài nguyên để giải quyết các việc đó. Mục tiêu của kế hoạch này: đo lại toàn bộ pipeline trên máy mới, tận dụng GPU, và tạo ra bộ số liệu so sánh trước/sau có thể dùng cho CV/phỏng vấn (Data Engineer/AI Engineer).

**Ưu tiên:** cross-encoder reranker, embedding GPU-accel, và BM25 (Phase 1-2) là trọng tâm chính — đây là phần đã có bằng chứng rõ ràng nhất (p95 gấp 3 lần, threshold chưa hiệu chỉnh, bug #8 chưa root-cause). So sánh LLM lớn hơn (Phase 3) là phần khám phá thêm, không phải trọng tâm — nếu 14B không chạy ổn, fallback về 7B không ảnh hưởng kết quả chính của kế hoạch.

## 2. So sánh cấu hình

| | Máy cũ (báo cáo 2026-07-23→25) | Máy mới |
|---|---|---|
| CPU | Intel i5-11400H @ 2.70GHz | Intel i5-12400F @ 2.50GHz |
| GPU | Không có | NVIDIA GeForce RTX 3050 6GB |
| RAM | 15.7 GB | 32.0 GB (2666 MT/s) |
| LLM đã benchmark | `qwen2.5:3b-instruct` (hạ từ 7B vì không GPU) | Baseline `qwen2.5:7b-instruct`, thử `qwen2.5:14b-instruct` |
| Embedding/Reranker | CPU-only (`sentence-transformers`) | Mục tiêu: CUDA |
| Corpus benchmark | Subset 2.000/61.068 văn bản Zalo | Subset 10.000/61.068 văn bản Zalo |

## 3. Phạm vi

**Trong phạm vi:**
- GPU-accelerate `HuggingFaceEmbeddings` (BGE-m3) và `CrossEncoder` reranker (BGE-reranker-v2-m3).
- Hiệu chỉnh `settings.reranker_gate_threshold` bằng dữ liệu thật (quét khoảng 0.60-0.85).
- Profiling chi phí build/lookup BM25 theo quy mô corpus (root-cause lỗi #8).
- Mở rộng corpus benchmark từ 2.000 lên 10.000 văn bản (giữ nguyên 447 văn bản bắt buộc theo gold set + noise ngẫu nhiên, seed cố định — theo đúng phương pháp đã dùng cho subset 2.000).
- So sánh LLM: `qwen2.5:7b-instruct` (baseline mới) vs `qwen2.5:14b-instruct` (thử nghiệm, có fallback).
- Thêm lớp đánh giá chất lượng câu trả lời (RAGAS faithfulness/answer relevance, LLM judge local qua Ollama) trên mẫu ~50-100 câu.
- Báo cáo kỹ thuật mới đối chiếu máy cũ/mới, cập nhật `risk-assessment-report.md`.

**Ngoài phạm vi:**
- Corpus full 61.068 văn bản (quá lớn cho project cá nhân — quyết định qua trao đổi, không phải giới hạn kỹ thuật).
- Migrate vector store (Qdrant/Milvus) — chưa cần thiết ở quy mô 10k.
- Parent-Document Retriever / table parser cho vấn đề chunking — vẫn ngoài phạm vi như risk report cũ đã note, không có bằng chứng mới nào trong kế hoạch này thay đổi kết luận đó.
- Fine-tuning LLM — kết luận không đổi (xem risk report mục 7).

## 4. Kiến trúc kế hoạch — 5 giai đoạn tuần tự

Mỗi giai đoạn có checkpoint đo số liệu thật (script sẵn có: `scripts/bench_latency.py`, `scripts/eval_zalo_recall.py`) trước khi chuyển sang giai đoạn kế — giữ đúng phương pháp "build → đo → sửa → đo lại" mà 2 báo cáo cũ đã dùng.

### Phase 0 — Baseline trên máy mới (chưa đổi code/config)
Chạy lại nguyên trạng `bench_latency.py` + `eval_zalo_recall.py` ở corpus 2.000 hiện có, `.env` y hệt cấu hình cũ (CPU-only, `qwen2.5:3b-instruct` hoặc 7b tuỳ máy chạy nổi). Mục đích: tách riêng phần cải thiện *do máy nhanh hơn thuần tuý* khỏi phần cải thiện *do đổi kiến trúc* (GPU, model lớn hơn) ở các phase sau. Không có mốc này thì không so sánh công bằng được ở Phase 4.

**Checkpoint:** Có số liệu p95/p50 + Recall@4/MRR ở corpus 2.000 trên máy mới, config cũ — đối chiếu trực tiếp với số liệu gốc trong `retrieval-serving-optimization-report.md` mục 6.

### Phase 1 — GPU-accelerate embedding/reranker, hiệu chỉnh threshold, profiling BM25
1. Chuyển `HuggingFaceEmbeddings` và `CrossEncoder` sang CUDA (`device="cuda"`), giữ nguyên fallback CPU nếu CUDA không sẵn có.
2. Đo lại 3 kịch bản `bench_latency.py` (Baseline/Optimized/Optimized+Reranker) ở corpus 2.000 — so CPU vs GPU, đặc biệt chi phí reranker (từng 5.09s→15.70s trên CPU).
3. Chạy `eval_zalo_recall.py --restart` với `reranker_gate_threshold` quét 0.60-0.85 (bước 0.05), chọn giá trị không làm giảm Recall/MRR so với luôn-rerank, chốt default vào `.env.example`.
4. Profile chi phí build/lookup BM25 theo corpus size (đo tại 2.000 và so chiếu lại số liệu Phase 0) — xác định nguyên nhân lỗi #8 trước khi scale lên 10k. Nếu cần, thêm persist/cache BM25 index ra đĩa thay vì rebuild mỗi lần ingest.

**Checkpoint:** Bảng so sánh CPU vs GPU cho p95/p50 (3 kịch bản) + threshold mặc định mới có căn cứ dữ liệu + kết luận root-cause lỗi #8 (kèm fix nếu cần).

### Phase 2 — Scale corpus lên 10.000 văn bản
1. Sinh subset 10.000 (447 bắt buộc + ~9.553 noise ngẫu nhiên, seed cố định) qua `scripts/fetch_zalo_legal_corpus.py --subset-size 10000`.
2. Ingest full 10k với embedding GPU (đo thời gian ingest thật, so với ước tính cũ).
3. Đo lại Recall@4/MRR (Dense/Hybrid/Hybrid+Reranker, threshold đã hiệu chỉnh ở Phase 1) trên toàn bộ 793 câu hỏi ở quy mô 10k.
4. Đo lại p95/p50 ở quy mô 10k — xác nhận/bác bỏ giả thuyết lỗi #8 (BM25 triệt tiêu lợi ích cache) bằng số liệu thật ở quy mô lớn hơn 2.000, với BM25 đã được tối ưu ở Phase 1 nếu có.

**Checkpoint:** Bảng Recall@4/MRR + p95/p50 ở 2.000 (Phase 0/1) vs 10.000 (Phase 2) — trả lời câu hỏi risk report từng đặt ra: "accuracy có giảm khi corpus lớn hơn không?"

### Phase 3 — So sánh chất lượng LLM sinh câu trả lời
1. Baseline `qwen2.5:7b-instruct` trên GPU (đã là default `.env.example`, giờ mới đủ tài nguyên chạy ổn định).
2. Thử `qwen2.5:14b-instruct` — VRAM 6GB không đủ tải full, sẽ offload một phần lên CPU qua Ollama. Đo P50/P95 latency + theo dõi VRAM/RAM. **Tiêu chí fallback:** nếu OOM, hoặc p95 vượt ngưỡng chấp nhận được (ví dụ >2x so với 7B) mà không có lợi ích chất lượng tương xứng, ghi nhận 14B là "thử nghiệm, không khuyến nghị production", giữ 7B làm default — không coi là thất bại của kế hoạch.
3. Thêm đánh giá chất lượng câu trả lời: RAGAS (faithfulness, answer relevance — không cần gold answer) dùng LLM judge chạy local qua Ollama, trên mẫu ~50-100 câu hỏi (giữ chi phí hợp lý, khác quyết định cũ "bỏ LLM-as-judge" vốn dựa trên máy yếu hơn).

**Checkpoint:** Bảng P50/P95 + điểm RAGAS cho 7B vs 14B — kết luận rõ ràng dùng model nào làm default.

### Phase 4 — Tổng hợp báo cáo
1. Viết báo cáo kỹ thuật mới `docs/engineering/reports/technical-reports/hardware-upgrade-benchmark-report.md` — đối chiếu máy cũ/mới side-by-side, đầy đủ bảng số liệu Phase 0-3, theo đúng format/tinh thần báo cáo cũ (có mục lỗi gặp phải, không tô hồng số liệu).
2. Cập nhật bảng trạng thái trong `risk-assessment-report.md` (mục 2, 5) — đóng các mục nay đã có số liệu thật.
3. Cập nhật `.env.example` nếu config mới tốt hơn (model default, threshold default).
4. Viết 1 đoạn tóm tắt số liệu ngắn (3-5 câu) dùng thẳng cho CV/phỏng vấn.

## 5. Rủi ro & mitigation

- **VRAM 6GB không đủ cho 14B** — mitigation: dùng GGUF quantized (Q4_K_M), theo dõi VRAM qua `nvidia-smi`, fallback về 7B nếu OOM hoặc latency không chấp nhận được (xem tiêu chí Phase 3).
- **Ingest 10k vẫn tốn thời gian dù có GPU** (parse/dedup vẫn CPU-bound, chỉ embedding được GPU-accel) — mitigation: time-box, tận dụng cơ chế ingest đã có sẵn cache/incremental, không cần ingest lại từ đầu nếu gián đoạn.
- **RAGAS cần LLM judge** — dùng model local qua Ollama (không dùng API trả phí ngoài), giữ đúng tinh thần "100% free/local" của project gốc.
- **CUDA không tương thích/driver thiếu trên máy Windows** — mitigation: Phase 1 bước đầu tiên là verify `torch.cuda.is_available()` và Ollama nhận GPU trước khi đổi code, có fallback CPU nếu không.

## 6. Deliverables

- Code: GPU support cho embedding/reranker (`app/vectorstore.py`, `app/reranker.py`), threshold default mới, fix BM25 nếu cần (`app/hybrid_retriever.py`).
- Script: subset 10k qua `fetch_zalo_legal_corpus.py` (đã hỗ trợ tham số `--subset-size`, không cần viết mới).
- Báo cáo: `hardware-upgrade-benchmark-report.md` mới + `risk-assessment-report.md` cập nhật.
- Test: mọi thay đổi code (device selection, threshold default) có test tương ứng, giữ suite hiện tại (155 test) xanh.

## 7. Kiểm chứng (verification)

Toàn bộ số liệu trong báo cáo Phase 4 phải trích trực tiếp từ output thật của `scripts/bench_latency.py` và `scripts/eval_zalo_recall.py` chạy trên máy mới — không suy diễn/ước tính. `pytest` xanh trước khi coi mỗi phase là hoàn thành.
