<a id="readme-top"></a>

# 🤖 RAG Chatbot — Document QA (Local, Free)

[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![CUDA](https://img.shields.io/badge/CUDA-GPU%20accelerated-76B900?logo=nvidia&logoColor=white)](app/device.py)
[![Tests](https://img.shields.io/badge/tests-202%20passed-brightgreen)](docs/engineering/reports/technical-reports/hardware-upgrade-benchmark-report.md)
[![Recall@4](https://img.shields.io/badge/Recall%404-97.7%25-blue)](docs/engineering/reports/technical-reports/hardware-upgrade-benchmark-report.md)
[![License: MIT](https://img.shields.io/github/license/nguyenkhang-1902/rag-chatbot-document-QA)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/nguyenkhang-1902/rag-chatbot-document-QA)](https://github.com/nguyenkhang-1902/rag-chatbot-document-QA/commits/master)

RAG chatbot hỏi-đáp trên tài liệu nội bộ (`.md` / `.docx`), chạy hoàn toàn local — không phụ thuộc API bên thứ ba trả phí/giới hạn quota. Stack: LangChain + Chroma + Ollama (Qwen2.5) + FastAPI + Streamlit, đóng gói phần app bằng Docker.

<details>
<summary>Mục lục</summary>

- [Demo](#demo)
- [Kết quả đo được](#kết-quả-đo-được)
- [Kiến trúc](#kiến-trúc)
- [Tính năng kỹ thuật](#tính-năng-kỹ-thuật)
- [Yêu cầu](#yêu-cầu)
- [Chạy lần đầu](#chạy-lần-đầu)
- [Test và benchmark](#test-và-benchmark)
- [Cấu hình](#cấu-hình)
- [Giới hạn đã biết](#giới-hạn-đã-biết)
- [Tài liệu kỹ thuật chi tiết](#tài-liệu-kỹ-thuật-chi-tiết)
- [License](#license)
- [Liên hệ](#liên-hệ)

</details>

## 🎬 Demo

<p align="center">
  <img src="docs/images/demo-answer.png" alt="Chatbot trả lời câu hỏi onboarding, trích nguồn từ nhiều phòng ban" width="700">
  <br>
  <em>Câu trả lời trích đúng nguồn từ nhiều phòng ban khác nhau (<code>hr/</code>, <code>legal_real/</code>) cho cùng 1 câu hỏi.</em>
</p>

<p align="center">
  <img src="docs/images/demo-refusal.png" alt="Chatbot từ chối trả lời khi tài liệu retrieve được không có thông tin phù hợp" width="700">
  <br>
  <em>Khi tài liệu retrieve được không thực sự trả lời được câu hỏi, chatbot từ chối thay vì bịa — chống hallucination hoạt động thật, không chỉ là mô tả trong README.</em>
</p>

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 📊 Kết quả đo được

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

`202 passed` trong `tests/` trên máy phát triển. Bản clone mới: 201 passed, 1 failed — `test_dept_classifier.py` cần tài liệu mẫu trong `data/raw/`, thư mục này không commit.

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 🏗️ Kiến trúc

**Ingest** — `python -m app.ingest data/raw`

```mermaid
flowchart TD
    A["data/raw/*.md, *.docx"] --> B["text_cleaner<br/>dọn rác, xoá boilerplate"]
    B --> C["metadata_schema, dept_classifier,<br/>dir_mismatch, title_mismatch<br/>tự suy metadata, cảnh báo sai thư mục/tiêu đề"]
    C --> D["injection_guard, pii_guard<br/>flag prompt injection, mask PII trước khi log"]
    D --> E["dedup<br/>exact-hash + semantic embedding"]
    E --> F["conflict_detection<br/>phát hiện nội dung mâu thuẫn giữa tài liệu"]
    F --> G["embed BAAI/bge-m3"]
    G --> H[("Chroma vector store")]
```

**Query** — `FastAPI /chat`, `/chat/stream`

```mermaid
flowchart TD
    Q["Câu hỏi"] --> S{"Semantic cache<br/>cosine > 0.95?"}
    S -- hit --> R1["Trả lời ngay<br/>bỏ qua retrieval + LLM"]
    S -- miss --> HR["hybrid_retriever<br/>BM25 + dense qua Reciprocal Rank Fusion"]
    HR --> GATE{"Confidence gate<br/>tuỳ chọn"}
    GATE -- confidence thấp --> RR["Reranker<br/>cross-encoder"]
    GATE -- confidence cao --> LLM["Ollama<br/>qwen2.5:7b/3b-instruct"]
    RR --> LLM
    LLM --> OUT["Câu trả lời + trích nguồn"]
    OUT --> UI["Streamlit UI<br/>qua API_URL"]
```

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## ⚙️ Tính năng kỹ thuật

**Retrieval.** Hybrid search kết hợp BM25 (mạnh với từ khoá hiếm — số hiệu điều luật, tên riêng) và dense retrieval (mạnh với ngữ nghĩa), fuse bằng Reciprocal Rank Fusion thay vì cộng điểm trực tiếp (2 thang đo không tương thích). Tokenizer tự chuẩn hoá bỏ dấu tiếng Việt cho BM25 — fix này đưa Recall@4 từ 61.1% lên 100% trên gold set nội bộ (chi tiết: `docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md`).

**Reranker có gate theo confidence.** Cross-encoder (`BAAI/bge-reranker-v2-m3`) chấm lại top ứng viên, nhưng chỉ thực sự chạy khi confidence dense retrieval thấp hơn ngưỡng cấu hình được — tránh trả thêm ~3 lần latency cho những câu hỏi mà retrieval đã đủ rõ.

**Semantic cache.** Cache câu trả lời theo tương đương ngữ nghĩa (không phải exact-match), RAM-only, bỏ qua toàn bộ retrieval+generation khi hit.

**Bảo mật (OWASP LLM01).** Hai lớp phòng thủ prompt injection gián tiếp: `injection_guard.py` quét pattern chỉ thị ẩn lúc ingest (flag, không tự động chặn), và prompt template bọc context trong `<context>` kèm chỉ dẫn rõ ràng coi nội dung là dữ liệu tham khảo, không phải chỉ thị. `pii_guard.py` quét email/SĐT/CCCD lúc ingest, mask trước khi ghi log.

**Data quality pipeline.** 12 case xử lý dữ liệu đầu vào thực tế được ghi lại (`docs/engineering/reports/case-studies/`): dữ liệu rác, thiếu metadata, sai thư mục, volume lớn, tài liệu lỗi, trùng lặp, tên file không khớp nội dung, mâu thuẫn nội dung giữa tài liệu — hiện chỉ hỗ trợ `.md`/`.docx`; case xử lý PDF (case-06) đã gỡ code do dữ liệu thật của dự án không dùng PDF, giữ lại report làm tư liệu.

**Serving.** Streaming response (giảm time-to-first-token), FastAPI tách biệt UI để test độc lập, GPU-accelerate embedding/reranker qua `app/device.py` (tự fallback CPU nếu không có CUDA).

**An toàn khi ingest song song với serving.** Ingest chạy ở tiến trình riêng, không cần dừng chatbot: chunk mới được thêm trước rồi mới xoá chunk cũ (tránh khoảng trống không tìm thấy tài liệu ở cả 2 bản), endpoint `POST /admin/reindex` để pipeline ingest báo cho server đang chạy làm mới BM25 index và xoá semantic cache — tránh trả lời theo dữ liệu đã lỗi thời. Dùng [scripts/ingest_and_reindex.py](scripts/ingest_and_reindex.py) để gộp 2 bước ingest + reindex thành 1 lệnh, tránh quên gọi. Đặt `ADMIN_API_KEY` trong `.env` để yêu cầu header `X-Admin-Api-Key` khi gọi endpoint này (mặc định không bật, endpoint mở).

**Backup định kỳ Chroma.** [scripts/backup_chroma.py](scripts/backup_chroma.py) copy toàn bộ thư mục Chroma persist ra nơi khác — `chroma.sqlite3` qua SQLite Online Backup API (an toàn khi server đang đọc/ghi cùng lúc), các file `.bin`/`.pickle` (segment HNSW) qua copy trực tiếp. Tự xoá bớt bản cũ nhất khi vượt `--keep` (mặc định giữ 7 bản). Chạy tay: `python scripts/backup_chroma.py --dest /đường/dẫn/khác`; đặt lịch định kỳ qua cron/Task Scheduler/n8n (chưa tự động hoá trong repo).

**Giới hạn context đưa vào prompt.** `format_docs()` (xem `app/chain.py::_fit_context_to_budget`) ước tính số token của context trước khi đưa vào prompt, tự cắt bớt chunk ít liên quan nhất (giữ ít nhất 1 chunk) nếu vượt `OLLAMA_NUM_CTX`, kèm log warning — tránh Ollama tự cắt âm thầm phía model.

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 📋 Yêu cầu

- [Ollama](https://ollama.com) cài trên máy (chạy native, không nằm trong Docker)
- Docker + Docker Compose
- Python 3.11 (để chạy script ingest ngoài Docker)

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 🚀 Chạy lần đầu

```bash
# 1. Cài model LLM qua Ollama trên host - trước khi docker-compose up
ollama pull qwen2.5:7b-instruct
# máy yếu hơn: ollama pull qwen2.5:3b-instruct rồi sửa OLLAMA_MODEL trong .env

# 2. Cài dependency Python (để chạy ingest)
pip install -r requirements/base.txt

# 3. Copy tài liệu vào data/raw/ (.md, .docx), rồi ingest
python -m app.ingest data/raw

# 4. Chạy app (FastAPI + Streamlit) bằng Docker
docker-compose up --build
```

Mở [http://localhost:8501](http://localhost:8501) để chat.

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 🧪 Test và benchmark

```bash
# Test suite
pip install -r requirements/base.txt
python -m pytest -v

# Benchmark Recall@4/MRR thật (cần Ollama + BGE-m3 + reranker chạy sẵn)
pip install datasets
python scripts/fetch_zalo_legal_corpus.py --out data/raw/legal_real --subset-size 2000
python scripts/eval_zalo_recall.py

# Benchmark p95 latency
python scripts/bench_latency.py
```

Vài fixture (PDF test case, gold set benchmark) không commit thẳng lên git — chỉ commit script sinh/tải, chạy 1 lần để có lại dữ liệu. Nếu chưa chạy, test/script phụ thuộc sẽ báo lỗi thiếu file — đây là hành vi mong đợi, tránh âm thầm dùng dữ liệu cũ/sai.

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 🔧 Cấu hình

Copy `.env.example` thành `.env` để chỉnh model, đường dẫn Chroma, top-k retriever, bật/tắt hybrid search, reranker, semantic cache, v.v. — xem `app/config.py`.

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## ⚠️ Giới hạn đã biết

- Không có auth/RBAC — project cá nhân/demo, không phải hệ thống production.
- Đánh giá chất lượng câu trả lời sinh ra mới ở mức RAGAS-lite qua LLM-judge chạy local (`scripts/eval_llm_judge.py`), và judge trùng model với một trong hai generator được chấm — không loại trừ được self-preference bias, chỉ dùng tham khảo.
- Prompt injection guard là phòng thủ theo pattern, không triệt để — có thể bị vượt qua bằng diễn đạt khéo léo.
- BM25 dùng `rank_bm25` (linear scan, không có inverted index) — chi phí lookup tăng nhanh hơn tuyến tính theo quy mô corpus (đo được: corpus tăng 4.86x, lookup tăng 8.6x). Cần đổi backend nếu scale vượt 10k văn bản.
- Cơ chế confidence-gate cho reranker đã thử và **bỏ** — đo thật cho thấy chậm hơn 4.2 lần mà không cải thiện recall, giữ `reranker_gate_threshold=None`.
- Cache (BM25 index + semantic cache) nằm trong RAM của tiến trình server — chạy nhiều replica thì mỗi replica có cache riêng, cần chuyển ra Redis; `POST /admin/reindex` hiện chỉ làm mới đúng replica được gọi.
- `num_ctx` mặc định của Ollama có thể thấp hơn giới hạn model — chỉnh qua Modelfile nếu cần context dài hơn.
- `host.docker.internal` hoạt động sẵn trên Docker Desktop (Windows/Mac); trên Linux cần Docker Engine ≥ 20.10 (đã cấu hình `extra_hosts` trong `docker-compose.yml`).

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 📚 Tài liệu kỹ thuật chi tiết

- [`case-studies/index.md`](docs/engineering/reports/case-studies/index.md) — 13 case study (12 case dữ liệu đầu vào + 1 case benchmark phần cứng), từng case có phân tích + code + test.
- [`retrieval-serving-optimization-report.md`](docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md) — tối ưu retrieval/serving (hybrid search, reranker, semantic cache, streaming), lỗi gặp phải và cách xử lý.
- [`hardware-upgrade-benchmark-report.md`](docs/engineering/reports/technical-reports/hardware-upgrade-benchmark-report.md) — benchmark GPU, scale corpus 2k→10k, so sánh LLM 7B vs 14B, root-cause nút cổ chai BM25. Chứa cả các giả thuyết đã bị dữ liệu bác bỏ và các hạn chế chưa giải quyết.
- [`risk-assessment-report.md`](docs/engineering/reports/technical-reports/risk-assessment-report.md) — đánh giá rủi ro bảo mật (prompt injection, PII) và trạng thái xử lý.

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>

## 📄 License

Phân phối theo giấy phép MIT — xem [`LICENSE`](LICENSE).

## 📬 Liên hệ

Nguyễn Minh Khang — [nguyenkhang1150@gmail.com](mailto:nguyenkhang1150@gmail.com) — [github.com/nguyenkhang-1902](https://github.com/nguyenkhang-1902)

Project: [github.com/nguyenkhang-1902/rag-chatbot-document-QA](https://github.com/nguyenkhang-1902/rag-chatbot-document-QA)

<p align="right">(<a href="#readme-top">về đầu trang</a>)</p>
