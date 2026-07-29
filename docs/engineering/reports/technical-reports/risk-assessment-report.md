# Báo cáo rủi ro — RAG Chatbot Document QA

Ngày khởi tạo: 2026-07-22. Cập nhật trạng thái xử lý: 2026-07-25, 2026-07-29 (Phase 1-3 nâng cấp phần cứng, xem `hardware-upgrade-benchmark-report.md`).
Phạm vi: `rag-chatbot-simple` (LangChain + Chroma + Ollama). Số liệu ở mục 1-4 trích từ báo cáo thực tế bên ngoài (nguồn ở mục 9), tham khảo mức độ rủi ro điển hình của kiến trúc RAG nói chung — có ghi chú riêng phần nào đã đối chiếu/đo được thật trên chính project này.

## Tóm tắt trạng thái

| Nhóm rủi ro | Trạng thái |
|---|---|
| 1. Quy mô dữ liệu (scale) | Chưa cần xử lý ở tầng Chroma (corpus ~10.000 văn bản, còn xa ngưỡng 1 triệu vector) — nhưng **đã đo thật + root-cause xong** rủi ro BM25 (mục lỗi #8) và xác nhận accuracy tự giảm khi corpus lớn hơn, xem `hardware-upgrade-benchmark-report.md` |
| 2. Retrieval — tốc độ & chất lượng | Đã xử lý phần lớn — Hybrid search + Reranker (đo Recall/MRR thật, cả CPU và GPU) + confidence-gated reranker (**đã thử hiệu chỉnh bằng dữ liệu thật — kết luận không hiệu quả, giữ nguyên tắt**) |
| 3. Chất lượng dữ liệu đầu vào & phát hiện lỗi | Đã xử lý đầy đủ — 6/6 mục có code + test |
| 4. Bảo mật | Đã xử lý 1 lớp phòng thủ (injection_guard + pii_guard + prompt hardening) — **chưa triệt để, còn là rủi ro cao nhất** |
| 5. Rủi ro vận hành phát sinh khi implement (không có trong khảo sát gốc) | Đã xử lý 4/4 — chi phí reranker trên GPU đã kiểm chứng thật (~7.7x nhanh hơn CPU) |

## 1. Nhóm rủi ro: Quy mô dữ liệu (scale)

- Retrieval accuracy tự giảm khi corpus lớn hơn dù không đổi gì khác — 1 báo cáo đo được accuracy giảm từ 58.6% xuống 43.2% khi corpus tăng từ 56K lên 1.13M token.
- ChromaDB là single-node — ở khoảng 1 triệu vector bắt đầu gặp timeout/connection issue dưới tải đồng thời.
- Index HNSW cần rebuild định kỳ nếu xoá/update tài liệu nhiều — entry bị xoá không giảm memory footprint.

**Đối chiếu thực tế:** corpus đã scale lên ~10.000 văn bản (`hardware-upgrade-benchmark-report.md`, Phase 2, 2026-07-29) — vẫn còn xa ngưỡng 1 triệu vector nêu trên, chưa chạm rủi ro Chroma single-node.

**Đã root-cause xong (2026-07-29) — chi phí BM25 tăng theo corpus size:** đo trực tiếp bằng `scripts/profile_bm25.py` ở 2 quy mô (5.948 chunk vs 28.882 chunk, tăng 4.86 lần) — chi phí lookup mỗi câu hỏi tăng **8.60 lần** (16.79ms → 144.35ms), tức tăng NHANH HƠN tuyến tính so với corpus size. Xác nhận nguyên nhân: `BM25Okapi` (thư viện `rank_bm25`) là linear scan trên toàn bộ corpus mỗi lần gọi, không có cấu trúc chỉ mục xấp xỉ (ANN) như Chroma HNSW. Đây chính là nguyên nhân lỗi #8 (`retrieval-serving-optimization-report.md`) — BM25 "ăn" lợi ích cache khi corpus lớn. Chưa sửa (persist ra đĩa không giải quyết được vì vấn đề là thuật toán lookup, không phải chi phí build) — khuyến nghị tương lai: thay `BM25Okapi` bằng backend có chỉ mục thật nếu corpus tiếp tục scale.

**Đã đo thật (2026-07-29) — accuracy tự giảm khi corpus lớn hơn (xác nhận bullet đầu tiên ở trên bằng số liệu CHÍNH project này, không chỉ trích báo cáo ngoài):** Recall@4 giảm 4.4-6.3 điểm % ở cả 3 chiến lược retrieval khi corpus tăng từ ~2k lên ~10k văn bản (Dense-only 93.6%→87.3%, Hybrid 95.5%→89.7%, Hybrid+Reranker 97.7%→93.3%) — cùng máy, cùng 793 câu hỏi, chỉ đổi quy mô corpus. Xem bảng đầy đủ ở `hardware-upgrade-benchmark-report.md` mục 7.1.

## 2. Nhóm rủi ro: Retrieval — tốc độ & chất lượng

- Câu hỏi ngắn/mơ hồ thường không khớp từ khoá với tài liệu, khiến retrieval sai ngay từ đầu.
- 90% lỗi RAG trong production được ghi nhận là do retrieval, không phải do LLM.
- Fixed-size chunking (`RecursiveCharacterTextSplitter`, đúng cái project đang dùng) có thể cắt ngang 1 bảng, hoặc tách câu hỏi khỏi câu trả lời trong tài liệu dạng FAQ.

**Đã xử lý:** Hybrid search (BM25 + dense qua RRF) + Reranker cross-encoder, đo thật trên 793 câu hỏi/benchmark Zalo Legal Text Retrieval — Recall@4 94.1% (Dense-only) → 97.6% (Hybrid+Reranker), MRR 0.863 → 0.904 (chi tiết `retrieval-serving-optimization-report.md`).

**Rủi ro mới phát hiện khi implement (không nằm trong khảo sát gốc):** lệch chuẩn hoá dấu tiếng Việt giữa câu hỏi và tài liệu (câu hỏi gõ không dấu, tài liệu có dấu) khiến BM25 mất gần hết tín hiệu từ khoá — đo thật: Recall@4 61.1% → 100% sau khi thêm bước bỏ dấu trước tokenize. Đây là rủi ro thật đặc thù tiếng Việt, không có trong 12 nguồn tham khảo gốc (chủ yếu tiếng Anh).

**Còn mở, chưa xử lý riêng:** câu hỏi ngắn/mơ hồ, chunking cắt ngang bảng/nội dung FAQ (đề xuất Parent-Document Retriever + table parser — chưa implement, xem mục 8).

**Đã xử lý thêm (2026-07-25) — confidence-gated reranker:** thêm `settings.reranker_gate_threshold` (mặc định `None` = giữ nguyên hành vi cũ, luôn rerank khi bật) — khi đặt giá trị VÀ reranker đang bật, chỉ thực sự gọi reranker khi điểm confidence dense retrieval (top-1, qua `dense_search_with_scores()`) dưới ngưỡng; confidence cao thì bỏ qua reranker, dùng thẳng kết quả hybrid để tiết kiệm latency (p95 đo thật tăng ~3 lần khi luôn rerank — xem mục 5 và `retrieval-serving-optimization-report.md`). Code + 4 test (`tests/test_chain.py`: threshold=None giữ hành vi cũ, confidence cao bỏ qua reranker, confidence thấp vẫn rerank, store không hỗ trợ điểm thì an toàn fallback về luôn rerank).

**Đã hiệu chỉnh bằng dữ liệu thật (2026-07-29) — KẾT LUẬN: gate không hiệu quả, giữ nguyên `None`.** Chạy `scripts/eval_zalo_recall.py --restart --gate-thresholds 0.60,...` trên máy có GPU/BGE-m3/reranker thật: threshold=0.60 cho Recall@4/MRR gần như y hệt luôn-rerank (97.6% vs 97.7%, 774 vs 775 hit) nhưng **chậm hơn ~4.2 lần** (5271.7s vs 1254.9s cho 793 câu) thay vì nhanh hơn — **root-cause đã xác minh:** điểm confidence dense (`similarity_search_with_relevance_scores()`) KHÔNG phải cosine similarity chuẩn hoá về [0,1] như tên gọi gợi ý — cảnh báo trong `pytest` cho giá trị `-0.41421356237309537`, đúng bằng `1 − √2`, tức thang điểm có dạng `1 − khoảng_cách_L2` (2 vector đơn vị trực giao → L2 = √2 → relevance âm). Miền giá trị thật xấp xỉ `[−0.41, 1]` và bị nén mạnh về phía dưới với các cặp liên quan vừa phải, nên ngưỡng cố định 0.60 gần như không bao giờ đạt được — gate chỉ thêm chi phí tính điểm mà không bỏ qua được lần rerank nào đáng kể. Dừng sweep sau 1 điểm dữ liệu (chi phí ~7-8 giờ cho 5 mức còn lại không tương xứng lợi ích). **Giữ `reranker_gate_threshold=None`** — không đặt default mới. Chi tiết: `hardware-upgrade-benchmark-report.md` mục 5.

## 3. Nhóm rủi ro: Chất lượng dữ liệu đầu vào & phát hiện lỗi

- **Tài liệu "rác"** (navigation menu, artifact định dạng, cookie banner/footer lẫn vào chunk).
- **Lỗi trích xuất text** (PDF scan/nhiều cột) — không có confidence flag báo hiệu.
- **Tài liệu thiếu hoàn toàn** — hệ thống không tự biết thiếu.
- **Metadata thiếu khi update** — gây lỗi filter/attribution.
- **Dữ liệu cũ (stale) / embedding rot** — similarity score không liên quan độ mới tài liệu.
- **Nội dung trùng lặp** — làm loãng embedding, relevance scoring không đáng tin.

**Đã xử lý đầy đủ, có code + test thật cho cả 6 mục** (case 01-11, xem `../case-studies/index.md`): dọn rác (`text_cleaner.py`), suy metadata (`metadata_schema.py`), phân loại sai thư mục (`dept_classifier.py`), coverage/log ingestion (`ingestion_log.py`), dedup 2 tầng exact-hash + semantic (`dedup.py` — đo thật trên corpus 2.000 văn bản: 0.86% chunk trùng lặp bị loại), tiêu đề không khớp nội dung (`title_mismatch.py`), incremental ingest chống stale data.

## 4. Nhóm rủi ro: Bảo mật — ĐÃ XỬ LÝ 1 LỚP, CHƯA TRIỆT ĐỂ

- **Prompt injection gián tiếp qua tài liệu đã ingest** (OWASP LLM01) — nếu 1 file chứa chỉ thị ẩn kiểu "bỏ qua hướng dẫn trước đó", model có thể làm theo khi chunk đó được retrieve.
- **Rò rỉ PII** — ingest dữ liệu thô chưa lọc (ticket hỗ trợ còn nguyên email/token) có thể bị trích dẫn lại khi trả lời câu hỏi không liên quan.

**Đã xử lý (2026-07-25) — 2 lớp phòng thủ:**

1. **Ingest-time flag (lớp 1):** `app/injection_guard.py` quét pattern (bỏ qua hướng dẫn, đóng vai, tiết lộ system prompt — cả tiếng Việt lẫn tiếng Anh) và `app/pii_guard.py` quét email/SĐT VN/CCCD-CMND (chỉ khi có từ khoá ngữ cảnh, tránh nhầm với số hiệu văn bản pháp lý) trên MỌI tài liệu lúc `ingest()`, ghi flag ra `.injection_flags.json`/`.pii_flags.json` — theo đúng nguyên tắc rule-based, flag-only (không tự động chặn ingest) đã dùng cho `title_mismatch.py`/`dir_mismatch.py`, verify 0 false-positive trên corpus thật (`tests/test_injection_guard.py`, `tests/test_pii_guard.py`). Giá trị PII khớp được **mask trước khi ghi log** (giữ 2 ký tự đầu/cuối, giữa thay `*`) để chính file flag không trở thành nguồn rò rỉ PII mới.
2. **Prompt-level defense (lớp 2):** `app/chain.py::PROMPT` bọc nội dung retrieve trong thẻ `<context>...</context>` kèm câu lệnh rõ ràng coi nội dung bên trong là dữ liệu tham khảo thô, không phải chỉ thị, không được thực thi.

**Giới hạn còn lại (thành thật, không phải đã xong 100%):** cả 2 lớp đều là "1 lớp phòng thủ", không triệt để — pattern-based detection ở lớp 1 có thể bị né bằng cách diễn đạt khéo léo (đồng nghĩa, chèn ký tự lạ, ngôn ngữ khác), và phòng thủ ở cấp prompt (lớp 2) là giới hạn đã biết của mọi LLM hiện tại, không phải bug riêng của project này — có thể bị vượt qua bằng kỹ thuật injection tinh vi hơn. Rủi ro giảm đáng kể so với trước (không có gì) nhưng **vẫn nên coi là rủi ro mở ở mức thấp hơn**, không đóng hẳn mục này.

## 5. Rủi ro vận hành phát sinh khi implement (không có trong khảo sát gốc mục 1-4)

- **Model bị tải lại mỗi request gây crash native trên Windows** (0xC0000005) — `HuggingFaceEmbeddings`/`CrossEncoder` (BGE-m3, reranker) không được cache, tái tạo mỗi lần gọi `answer()`. Đã sửa bằng cache cấp module (`retrieval-serving-optimization-report.md` mục lỗi #3, #4).
- **Chi phí reranker (cross-encoder) cao hơn nhiều so với ước tính ban đầu** — p95 latency tăng ~3 lần khi bật reranker (5.09s → 15.70s) trên máy CPU-only, dù chỉ chấm ~20 ứng viên. Đã đo thật, xử lý bằng cách để tắt mặc định và tài liệu hoá bảng đánh đổi theo tình huống sử dụng. **Đã kiểm chứng với GPU (2026-07-29):** thêm `device="cuda"` cho `HuggingFaceEmbeddings`/`CrossEncoder` (`app/device.py`, fallback CPU nếu không có GPU) — đo thật trên cùng corpus/câu hỏi: riêng bước Hybrid+Reranker (embedding+BM25+rerank, không qua LLM) nhanh hơn **~7.7 lần** trên GPU (2h42m → 21 phút cho 793 câu). Xem `hardware-upgrade-benchmark-report.md` mục 4.
- **Test suite phụ thuộc ngầm vào `.env` máy chạy** — rủi ro thuộc quy trình QA (không phải rủi ro runtime với người dùng cuối), phát hiện khi đổi cấu hình reranker khiến 6 test tự nhiên fail dù không ai chủ đích test hành vi đó. Đã sửa bằng cách ép giá trị mặc định qua fixture, không phụ thuộc `.env`.
- **Dữ liệu benchmark ngoài (Zalo dataset) có 2 corpus-id trỏ cùng một nội dung** — gây lệch gold set khi tầng dedup exact-hash xoá đúng 1 bản trùng. Đã phát hiện qua coverage check (447/447 sau khi sửa), rủi ro chỉ ảnh hưởng số liệu benchmark, không ảnh hưởng người dùng thật.

## 6. Kỹ thuật phát hiện/đánh giá đã biết (tham khảo)

- **LLM-as-Judge**: 1 LLM chấm điểm câu trả lời dựa trên (câu hỏi, context, câu trả lời), không cần biết trước đáp án đúng.
- **RAGAS**: framework chuẩn, không cần gold answer, 4 chiều: accuracy, freshness, completeness, classification.
- **Sampling định kỳ**: lấy mẫu 1 tập câu hỏi, theo dõi xu hướng chất lượng theo thời gian thay vì chấm 100%.
- **Model chấm điểm nhẹ, real-time**: model phân loại nhỏ chấm confidence cho mọi câu trả lời production, nhanh hơn LLM-as-judge tới 6 lần.

**Quyết định áp dụng thực tế:** chủ động không dùng LLM-as-Judge cho toàn bộ 12 case — chi phí (thời gian + độ tin cậy phán đoán chủ quan) không đáng so với lợi ích ở quy mô dự án. Toàn bộ 12 case xử lý bằng rule-based/keyword-based, chỉ dùng embedding khi rule-based thật sự không đủ, và verify bằng benchmark thật (gold set case 04, benchmark Zalo) thay vì LLM chấm điểm.

## 7. Fine-tuning LLM có còn cần thiết không?

Kết luận không đổi: RAG là lựa chọn mặc định cho ứng dụng có câu trả lời phụ thuộc dữ liệu hay đổi — fine-tuning "nướng" dữ liệu vào trọng số, lỗi thời ngay khi dữ liệu gốc đổi. **Áp dụng vào project này**: không cần fine-tune — toàn bộ rủi ro đã liệt kê ở mục 1-4 nằm ở tầng dữ liệu/retrieval, không phải do model thiếu kiến thức. Kết luận này không thay đổi sau khi implement.

## 8. Trạng thái xử lý theo thứ tự ưu tiên

1. **Chất lượng dữ liệu & phát hiện lỗi (mục 3)** — ĐÃ XONG (code + test thật).
2. **Retrieval — tốc độ & chất lượng (mục 2)** — ĐÃ XONG PHẦN LỚN (Hybrid + Reranker đo thật cả CPU/GPU, confidence-gated reranker đã hiệu chỉnh bằng dữ liệu thật — kết luận không hiệu quả, giữ tắt); còn mở: câu hỏi ngắn/mơ hồ, chunking cắt bảng/FAQ (đề xuất Parent-Document Retriever + Markdown/HTML table parser trước khi chunk — **chưa implement**, chỉ là khuyến nghị, chưa có bằng chứng thật trên project này chứng minh nó là vấn đề — không có ticket/gold-set nào ghi nhận lỗi do bảng bị cắt).
3. **Bảo mật (mục 4)** — ĐÃ XỬ LÝ 1 LỚP (injection_guard + pii_guard + prompt hardening) — còn mở ở mức thấp hơn (pattern-based/prompt-level đều không triệt để 100%).
4. **Quy mô dữ liệu (mục 1)** — CHƯA CẦN xử lý ở tầng Chroma — corpus hiện tại (~10.000 văn bản) còn xa ngưỡng rủi ro nêu trong khảo sát gốc; đề xuất Qdrant/Milvus khi scale lên 50K-100K văn bản chỉ là khuyến nghị tương lai, chưa cần hành động. Đã root-cause xong rủi ro BM25 (lỗi #8) và đo thật accuracy giảm theo corpus size — xem mục 1.

## 9. Nguồn tham khảo

- [The Quality Wall: Why RAG Retrieval Degrades Silently](https://elucidx.ca/insights/2026-06-24-quality-wall-rag-retrieval/)
- [Why RAG Systems Fail in Production — DigitalOcean](https://www.digitalocean.com/community/conceptual-articles/why-rag-systems-fail-in-production)
- [RAG in Production: What Nobody Tells You Until You're Debugging It](https://www.zartis.com/rag-in-production-what-nobody-tells-you-until-youre-debugging-it/)
- [Your Chunks Failed Your RAG in Production](https://towardsdatascience.com/your-chunks-failed-your-rag-in-production/)
- [Why RAG Pipelines Fail in Production: A Data Quality Diagnosis](https://forage.ai/blog/why-rag-pipelines-fail-in-production/)
- [RAG Pipeline Challenges: From Data Ingestion to Retrieval](https://unstructured.io/insights/rag-pipeline-challenges-from-data-ingestion-to-retrieval)
- [ChromaDB in RAG: Advantages, Limits and Alternatives](https://edana.ch/en/2026/02/08/pros-and-cons-of-chromadb-for-retrieval-augmented-generation-great-for-getting-started-but-risky/)
- [Issue #117 - Scaling Vector Search: HNSW and Approximate Search](https://mlpills.substack.com/p/issue-117-scaling-vector-search-hnsw)
- [Data ingestion strategies: building a quality foundation — Anyscale Docs](https://docs.anyscale.com/rag/quality-improvement/data-ingestion-strategies)
- [10 Common RAG Mistakes We Keep Seeing in Production](https://towardsdatascience.com/10-common-rag-mistakes-we-keep-seeing-in-production/)
- [10 Systems That Duplicate Content and Cause Errors in RAG Systems](https://shelf.io/blog/10-ways-duplicate-content-can-cause-errors-in-rag-systems/)
- [How Do RAG Systems Handle Outdated Information?](https://www.amicited.com/faq/how-do-rag-systems-handle-outdated-information/)
- [LLM01:2025 Prompt Injection — OWASP Gen AI Security Project](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
- [Prompt Injection Examples That Expose Real AI Security Risks](https://www.lasso.security/blog/prompt-injection-examples)
- [Keeping Your Data Safe in RAG Applications](https://medium.com/@dharamai2024/keeping-your-data-safe-in-rag-applications-problems-risks-real-world-solutions-978f41149ded)
- [LLM Knowledge Base Data Quality: Standards, Checks, and Tools](https://atlan.com/know/llm-knowledge-base-data-quality/)
- [Real-Time Evaluation Models for RAG: Who Detects Hallucinations Best?](https://cleanlab.ai/blog/rag-evaluation-models/)
- [Master LLM Evaluation: RAGAS and LLM-as-Judge](https://letsdatascience.com/blog/llm-evaluation-ragas-llm-as-judge-and-production-evals)
- [Fine-Tuning vs RAG: Key Differences Explained (2026 Guide)](https://orq.ai/blog/finetuning-vs-rag)
- [RAG vs Fine-Tuning in 2026: A Decision Framework for LLM Teams](https://winder.ai/rag-vs-fine-tuning-2026-decision-framework/)
