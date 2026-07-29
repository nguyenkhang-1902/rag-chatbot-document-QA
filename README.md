# RAG Chatbot — Document QA (Local, Free)

RAG chatbot hỏi-đáp trên tài liệu nội bộ (`.md` / `.docx` / `.pdf`), chạy hoàn toàn local — không phụ thuộc API bên thứ ba trả phí/giới hạn quota. Stack: LangChain + Chroma + Ollama (Qwen2.5) + FastAPI + Streamlit, đóng gói phần app bằng Docker.

`Python 3.11` · `160 test pass` · `Recall@4 97.7%` · `CUDA` · `Docker`

## Kết quả đo được

Đo thật trên benchmark [Zalo AI Challenge 2021 — Legal Text Retrieval](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn) (793 câu hỏi thật, corpus văn bản luật thật) qua `scripts/eval_zalo_recall.py` — không phải số ước lượng. Đo ở **hai quy mô corpus** để thấy được ảnh hưởng của scale, không chỉ lấy con số đẹp nhất.

| Chiến lược | Recall@4 (2k văn bản) | Recall@4 (10k văn bản) | MRR (2k) | MRR (10k) |
|---|---|---|---|---|
| Dense-only | 93.6% | 87.3% | 0.859 | 0.774 |
| Hybrid (BM25 + dense, RRF) | 95.5% | 89.7% | 0.866 | 0.781 |
| Hybrid + Reranker | **97.7%** | **93.3%** | **0.906** | **0.843** |

Accuracy giảm 4.4-6.3 điểm % khi corpus tăng 5 lần — nhưng **khoảng cách giữa Hybrid+Reranker và Dense-only lại nới rộng** (4.1 → 6.0 điểm %), tức corpus càng lớn thì hybrid + rerank càng đáng giá.

| Kịch bản (`scripts/bench_latency.py`, corpus 10k, GPU) | p95 latency |
|---|---|
| Baseline (hybrid/cache/reranker tắt) | 10.52s |
| Optimized (hybrid + cache bật, reranker tắt) | 8.30s |
| Optimized + Reranker | 17.37s |

Reranker mặc định **tắt** cho demo tương tác (`USE_RERANKER=false`) — ưu tiên phản hồi nhanh; số Recall/MRR ở trên đo độc lập qua script eval nên không phụ thuộc cấu hình runtime lúc demo. Chuyển embedding/reranker sang GPU (CUDA) rút thời gian chạy eval toàn bộ pipeline Hybrid+Reranker từ `2h42m` xuống `21 phút` (~7.7x).

Hai hướng tối ưu đã thử và **bị bác bỏ bằng dữ liệu**, giữ lại cấu hình đơn giản hơn: confidence-gated reranker (chậm hơn 4.2 lần mà recall không đổi) và LLM `qwen2.5:14b-instruct` (chậm hơn 2.9-4.2 lần mà không cho thấy chất lượng tốt hơn 7B).

`160 passed, 4 skipped` trong `tests/` (test bị skip cần fixture/dữ liệu sinh từ script, xem mục Testing bên dưới).

## Kiến trúc

```
Ingest (python -m app.ingest data/raw)
  data/raw/*.md,.docx,.pdf
    -> pdf_loader / text_cleaner        (đọc PDF nhiều cột + scan ảnh OCR, dọn rác)
    -> metadata_schema, dept_classifier, dir_mismatch, title_mismatch
                                          (tự suy metadata, cảnh báo sai thư mục/tiêu đề)
    -> injection_guard, pii_guard        (flag prompt injection, mask PII trước khi log)
    -> dedup                             (loại trùng: exact-hash + semantic embedding)
    -> conflict_detection                (phát hiện nội dung mâu thuẫn giữa tài liệu)
    -> embed (BAAI/bge-m3) -> Chroma (vector store)

Query (FastAPI /chat, /chat/stream)
  câu hỏi
    -> semantic cache (cosine > 0.95)?  -> hit: trả ngay, bỏ qua retrieval+LLM
    -> hybrid_retriever: BM25 + dense qua Reciprocal Rank Fusion
    -> confidence gate (tuỳ chọn) -> reranker cross-encoder (nếu bật)
    -> Ollama (qwen2.5:7b/3b-instruct) -> câu trả lời + trích nguồn
    -> Streamlit UI (streamlit_app.py) qua API_URL
```

## Tính năng kỹ thuật

**Retrieval.** Hybrid search kết hợp BM25 (mạnh với từ khoá hiếm — số hiệu điều luật, tên riêng) và dense retrieval (mạnh với ngữ nghĩa), fuse bằng Reciprocal Rank Fusion thay vì cộng điểm trực tiếp (2 thang đo không tương thích). Tokenizer tự chuẩn hoá bỏ dấu tiếng Việt cho BM25 — fix này đưa Recall@4 từ 61.1% lên 100% trên gold set nội bộ (chi tiết: `docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md`).

**Reranker có gate theo confidence.** Cross-encoder (`BAAI/bge-reranker-v2-m3`) chấm lại top ứng viên, nhưng chỉ thực sự chạy khi confidence dense retrieval thấp hơn ngưỡng cấu hình được — tránh trả thêm ~3 lần latency cho những câu hỏi mà retrieval đã đủ rõ.

**Semantic cache.** Cache câu trả lời theo tương đương ngữ nghĩa (không phải exact-match), RAM-only, bỏ qua toàn bộ retrieval+generation khi hit.

**Bảo mật (OWASP LLM01).** Hai lớp phòng thủ prompt injection gián tiếp: `injection_guard.py` quét pattern chỉ thị ẩn lúc ingest (flag, không tự động chặn), và prompt template bọc context trong `<context>` kèm chỉ dẫn rõ ràng coi nội dung là dữ liệu tham khảo, không phải chỉ thị. `pii_guard.py` quét email/SĐT/CCCD lúc ingest, mask trước khi ghi log.

**Data quality pipeline.** 12 case xử lý dữ liệu đầu vào thực tế, mỗi case có code + test riêng (`docs/engineering/reports/case-studies/`): dữ liệu rác, thiếu metadata, sai thư mục, volume lớn, định dạng khó đọc cho LLM (PDF nhiều cột/scan ảnh), tài liệu lỗi, trùng lặp, tên file không khớp nội dung, mâu thuẫn nội dung giữa tài liệu.

**Serving.** Streaming response (giảm time-to-first-token), FastAPI tách biệt UI để test độc lập, GPU-accelerate embedding/reranker qua `app/device.py` (tự fallback CPU nếu không có CUDA).

**An toàn khi ingest song song với serving.** Ingest chạy ở tiến trình riêng, không cần dừng chatbot: chunk mới được thêm trước rồi mới xoá chunk cũ (tránh khoảng trống không tìm thấy tài liệu ở cả 2 bản), endpoint `POST /admin/reindex` để pipeline ingest báo cho server đang chạy làm mới BM25 index và xoá semantic cache — tránh trả lời theo dữ liệu đã lỗi thời.

## Yêu cầu

- [Ollama](https://ollama.com) cài trên máy (chạy native, không nằm trong Docker)
- Docker + Docker Compose
- Python 3.11 (để chạy script ingest ngoài Docker)
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) — chỉ cần cho PDF dạng scan ảnh

## Chạy lần đầu

```bash
# 1. Cài model LLM qua Ollama trên host - trước khi docker-compose up
ollama pull qwen2.5:7b-instruct
# máy yếu hơn: ollama pull qwen2.5:3b-instruct rồi sửa OLLAMA_MODEL trong .env

# 2. Cài dependency Python (để chạy ingest)
pip install -r requirements/base.txt

# 3. Copy tài liệu vào data/raw/ (.md, .docx, .pdf), rồi ingest
python -m app.ingest data/raw

# 4. Chạy app (FastAPI + Streamlit) bằng Docker
docker-compose up --build
```

Mở [http://localhost:8501](http://localhost:8501) để chat.

## Testing & benchmark

```bash
# Test suite
pip install -r requirements/base.txt
python -m pytest -v

# Benchmark Recall@4/MRR thật (cần Ollama + BGE-m3 + reranker chạy sẵn)
pip install -r requirements/quality-test.txt
python scripts/fetch_zalo_legal_corpus.py --out data/raw/legal_real --subset-size 2000
python scripts/eval_zalo_recall.py

# Benchmark p95 latency
python scripts/bench_latency.py
```

Vài fixture (PDF test case, gold set benchmark) không commit thẳng lên git — chỉ commit script sinh/tải, chạy 1 lần để có lại dữ liệu. Nếu chưa chạy, test/script phụ thuộc sẽ báo lỗi thiếu file — đây là hành vi mong đợi, tránh âm thầm dùng dữ liệu cũ/sai.

## Cấu hình

Copy `.env.example` thành `.env` để chỉnh model, đường dẫn Chroma, top-k retriever, bật/tắt hybrid search, reranker, semantic cache, v.v. — xem `app/config.py`.

## Giới hạn đã biết

- Không có auth/RBAC — project cá nhân/demo, không phải hệ thống production.
- Đánh giá chất lượng câu trả lời sinh ra mới ở mức RAGAS-lite qua LLM-judge chạy local (`scripts/eval_llm_judge.py`), và judge trùng model với một trong hai generator được chấm — không loại trừ được self-preference bias, chỉ dùng tham khảo.
- Prompt injection guard là phòng thủ theo pattern, không triệt để — có thể bị vượt qua bằng diễn đạt khéo léo.
- BM25 dùng `rank_bm25` (linear scan, không có inverted index) — chi phí lookup tăng nhanh hơn tuyến tính theo quy mô corpus (đo được: corpus tăng 4.86x, lookup tăng 8.6x). Cần đổi backend nếu scale vượt 10k văn bản.
- Cơ chế confidence-gate cho reranker đã thử và **bỏ** — đo thật cho thấy chậm hơn 4.2 lần mà không cải thiện recall, giữ `reranker_gate_threshold=None`.
- Cache (BM25 index + semantic cache) nằm trong RAM của tiến trình server — chạy nhiều replica thì mỗi replica có cache riêng, cần chuyển ra Redis; `POST /admin/reindex` hiện chỉ làm mới đúng replica được gọi.
- `num_ctx` mặc định của Ollama có thể thấp hơn giới hạn model — chỉnh qua Modelfile nếu cần context dài hơn.
- `host.docker.internal` hoạt động sẵn trên Docker Desktop (Windows/Mac); trên Linux cần Docker Engine ≥ 20.10 (đã cấu hình `extra_hosts` trong `docker-compose.yml`).

## Tài liệu kỹ thuật chi tiết

- [`case-studies/index.md`](docs/engineering/reports/case-studies/index.md) — 13 case study (12 case dữ liệu đầu vào + 1 case benchmark phần cứng), từng case có phân tích + code + test.
- [`retrieval-serving-optimization-report.md`](docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md) — tối ưu retrieval/serving (hybrid search, reranker, semantic cache, streaming), lỗi gặp phải và cách xử lý.
- [`hardware-upgrade-benchmark-report.md`](docs/engineering/reports/technical-reports/hardware-upgrade-benchmark-report.md) — benchmark GPU, scale corpus 2k→10k, so sánh LLM 7B vs 14B, root-cause nút cổ chai BM25. Chứa cả các giả thuyết đã bị dữ liệu bác bỏ và các hạn chế chưa giải quyết.
- [`risk-assessment-report.md`](docs/engineering/reports/technical-reports/risk-assessment-report.md) — đánh giá rủi ro bảo mật (prompt injection, PII) và trạng thái xử lý.
