# RAG Chatbot Simple

Personal RAG chatbot chạy hoàn toàn local/free: LangChain + Chroma + Ollama + Streamlit + FastAPI, đóng gói phần app bằng Docker.

## Yêu cầu
- [Ollama](https://ollama.com) cài trên máy (chạy native, không nằm trong Docker).
- Docker + Docker Compose.
- Python 3.11 (để chạy script ingest ngoài Docker; đã test và chạy được trên 3.10 trong quá trình phát triển).

## Chạy lần đầu

1. Cài model LLM qua Ollama trên host — **trước khi** `docker-compose up`:
   ```bash
   ollama pull qwen2.5:7b-instruct
   # máy yếu hơn: ollama pull qwen2.5:3b-instruct rồi sửa OLLAMA_MODEL trong .env
   ```

2. Cài dependency Python (để chạy ingest):
   ```bash
   pip install -r requirements.txt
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
pip install -r requirements.txt
python -m pytest -v
```

## Cấu hình
Copy `.env.example` thành `.env` để chỉnh model, đường dẫn Chroma, top-k retriever, v.v.

## Giới hạn đã biết
- Không có auth/RBAC — project cá nhân/demo, không phải hệ thống production.
- `num_ctx` mặc định của Ollama có thể thấp hơn giới hạn model — chỉnh qua Modelfile nếu cần context dài hơn.
- `host.docker.internal` hoạt động sẵn trên Docker Desktop (Windows/Mac); trên Linux cần Docker Engine ≥ 20.10 (đã cấu hình `extra_hosts` trong `docker-compose.yml`).
- Không có bộ eval (RAGAS) — đánh giá chất lượng câu trả lời chủ yếu thủ công.
