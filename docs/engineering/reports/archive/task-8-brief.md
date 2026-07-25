### Task 8: Docs & config cuối — `README.md`, `.env.example`, `.gitignore`

**Files:**
- Create: `README.md`
- Create: `.env.example`
- Create: `.gitignore`

Task này không có code cần test — viết trực tiếp rồi commit. Sau khi viết xong, chạy lại toàn bộ suite để xác nhận không có gì hỏng.

- [ ] **Step 1: Write `.env.example`**

```
CHROMA_PATH=chroma_db
CHROMA_COLLECTION=documents
EMBEDDING_MODEL=BAAI/bge-m3
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct
RETRIEVER_TOP_K=4
```

- [ ] **Step 2: Write `.gitignore`**

```
chroma_db/
data/raw/*
!data/raw/.gitkeep
__pycache__/
*.pyc
.env
.venv/
.pytest_cache/
```

- [ ] **Step 3: Write `README.md`**

```markdown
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
```

- [ ] **Step 4: Verify full test suite still green**

Run: `python3 -m pytest -v`
Expected: tất cả 20 test từ Task 1-7 PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md .env.example .gitignore
git commit -m "docs: README, env example, gitignore"
```

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 7 commit trước, đừng re-init.
- Report (Write tool, đường dẫn Windows):
  `D:\Project\rag-chatbot-simple\docs\engineering\reports\task-8-report.md`
  Gồm: việc đã làm, output `python3 -m pytest -v` đầy đủ (20 test), **đoạn review tự đánh giá 4-8 câu về TOÀN BỘ project** (không chỉ Task 8 — bạn là task cuối, hãy đọc nhanh qua các file đã có trong `/tmp/rag-chatbot-simple` và nhận xét tổng thể: cấu trúc có nhất quán không, README có đủ để người khác chạy lại không, có gì thiếu rõ ràng so với mục tiêu "chạy free, đóng gói Docker, hỏi đáp tài liệu cá nhân" không), commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.
