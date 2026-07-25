# RAG Chatbot Simple

Personal RAG chatbot chạy hoàn toàn local/free: LangChain + Chroma + Ollama + Streamlit + FastAPI, đóng gói phần app bằng Docker.

## Yêu cầu
- [Ollama](https://ollama.com) cài trên máy (chạy native, không nằm trong Docker).
- Docker + Docker Compose.
- Python 3.11 (để chạy script ingest ngoài Docker; đã test và chạy được trên 3.10 trong quá trình phát triển).
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) cài trên máy (binary hệ thống, không cài qua pip) — cần cho việc đọc PDF dạng scan ảnh khi ingest (`app/pdf_loader.py`). Nếu không cài, ingest vẫn chạy được với PDF thường/nhiều cột, chỉ riêng PDF scan ảnh sẽ báo lỗi.

## Chạy lần đầu

1. Cài model LLM qua Ollama trên host — **trước khi** `docker-compose up`:
   ```bash
   ollama pull qwen2.5:7b-instruct
   # máy yếu hơn: ollama pull qwen2.5:3b-instruct rồi sửa OLLAMA_MODEL trong .env
   ```

2. Cài dependency Python (để chạy ingest):
   ```bash
   pip install -r requirements/base.txt
   ```

3. Copy tài liệu cần hỏi đáp vào `data/raw/` (hỗ trợ `.md`, `.docx`, `.pdf`), rồi ingest:
   ```bash
   python -m app.ingest data/raw
   ```

4. Chạy app (FastAPI + Streamlit) bằng Docker:
   ```bash
   docker-compose up --build
   ```

5. Mở [http://localhost:8501](http://localhost:8501) để chat.

## Chạy test
```bash
pip install -r requirements/base.txt
python -m pytest -v
```

## Fixture/dữ liệu test sinh từ script (không commit lên git)
Vài fixture/benchmark là dữ liệu lớn hoặc tải từ nguồn ngoài — thay vì commit thẳng lên git, chỉ commit **script sinh/tải**, chạy 1 lần để có lại dữ liệu:

- **`tests/fixtures/case6/`** (PDF nhiều cột + PDF scan ảnh, dùng test `app/pdf_loader.py`): sinh bằng script, cần thêm dependency riêng (không phải dependency production):
  ```bash
  pip install -r requirements/quality-test.txt
  python scripts/quality_fixtures/generate_case6_fixtures.py
  ```
- **`scripts/quality_fixtures/gold_set_zalo.json`** (793 câu hỏi/nhãn thật từ benchmark Zalo AI Challenge 2021 Legal Text Retrieval, dùng cho `scripts/eval_zalo_recall.py`/`scripts/check_zalo_coverage.py`): tải kèm theo bước lấy corpus thật (xem `docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md` mục runbook):
  ```bash
  python scripts/fetch_zalo_legal_corpus.py --out data/raw/legal_real --subset-size 2000
  ```

Nếu chưa chạy các lệnh trên, các test/script phụ thuộc fixture tương ứng sẽ lỗi thiếu file — đây là hành vi mong đợi (không âm thầm dùng dữ liệu cũ/sai).

## Cấu hình
Copy `.env.example` thành `.env` để chỉnh model, đường dẫn Chroma, top-k retriever, v.v.

## Giới hạn đã biết
- Không có auth/RBAC — project cá nhân/demo, không phải hệ thống production.
- `num_ctx` mặc định của Ollama có thể thấp hơn giới hạn model — chỉnh qua Modelfile nếu cần context dài hơn.
- `host.docker.internal` hoạt động sẵn trên Docker Desktop (Windows/Mac); trên Linux cần Docker Engine ≥ 20.10 (đã cấu hình `extra_hosts` trong `docker-compose.yml`).
- Không có bộ eval (RAGAS) — đánh giá chất lượng câu trả lời chủ yếu thủ công.
