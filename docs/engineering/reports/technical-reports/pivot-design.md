# RAG Chatbot — Pivot đơn giản hoá (LangChain + Ollama + Docker)

Ngày: 2026-07-21
Trạng thái: Đã duyệt (tạm thời) — chuyển sang lập implementation plan.
Vị trí gốc: bản đầu tiên được brainstorm trong `D:\Project\RAG chatbot - Document QA\docs\superpowers\specs\` (project v2, RBAC/JWT/audit). Project này được tách thành folder riêng theo yêu cầu, để độc lập hoàn toàn với v2 (không auth/RBAC/audit).
Liên quan: không thay thế v2 — v2 giữ nguyên, không xoá, không đụng tới. Đây là project cá nhân riêng, phạm vi tách biệt.

## 1. Bối cảnh & lý do pivot

Project v2 (RBAC 3 lớp, JWT, custom `RAGService` không qua LangChain, hybrid LLM backend Groq/Gemini/LMStudio) đang bị chặn ở bước test model vì Groq và OpenRouter hết quota. Thay vì tiếp tục vá vấn đề quota, quyết định mở một pivot riêng: hạ tiêu chuẩn xuống 1 project cá nhân, mục tiêu có **kết quả chạy thật** (không chỉ code), toàn bộ miễn phí, dùng LLM local qua Ollama để không phụ thuộc quota bên ngoài.

Đã chốt qua brainstorming:
- Pivot toàn bộ sang LangChain (không tự viết RAGService).
- Bỏ RBAC/JWT/audit log/Postgres/Qdrant — chỉ giữ RAG QA thuần (upload/ingest tài liệu → hỏi đáp).
- Thêm Docker để có tính đóng gói, nhưng Ollama chạy native trên host (không container hoá) để tránh rủi ro GPU passthrough (NVIDIA Container Toolkit) trên máy cấu hình vừa phải.
- Project sống trong folder riêng `D:\Project\rag-chatbot-simple\`, độc lập hoàn toàn với `D:\Project\RAG chatbot - Document QA\` (v2).

## 2. Kiến trúc

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Orchestration | LangChain (`langchain`, `langchain-community`, `langchain-ollama`) | Đúng tinh thần pivot, tận dụng ecosystem có sẵn thay vì tự viết pipeline |
| Vector store | ChromaDB embedded, persist local (thư mục `chroma_db/`) | Không cần service/Docker riêng, không cần Qdrant/Docker phức tạp như v2 |
| Embedding | `BAAI/bge-m3` qua `HuggingFaceEmbeddings` | Giữ chất lượng tiếng Việt + Anh đã kiểm chứng ở v2, không cần đổi model |
| LLM | Ollama, model Qwen2.5 (3B hoặc 7B-instruct tuỳ VRAM máy) | Model đã test ổn với LM Studio; chuyển sang Ollama để bỏ phụ thuộc quota Groq/OpenRouter; context length nâng qua `num_ctx` trong Modelfile thay vì bị khoá 2048 |
| UI | Streamlit | Nhanh, đơn giản, đúng như các repo tham khảo |
| API | FastAPI — `POST /chat` (và script/CLI riêng cho ingest, không cần route `/ingest`) | Tách backend khỏi UI, có thể test độc lập |
| Đóng gói | docker-compose container hoá 2 service: `api` (FastAPI) và `ui` (Streamlit). Ollama **không** nằm trong compose — chạy native trên host, app gọi qua `OLLAMA_BASE_URL=http://host.docker.internal:11434` | Có `docker-compose up` cho phần app (tính đóng gói), tránh cấu hình GPU passthrough phức tạp/dễ lỗi cho Ollama |

**Không có** (ngoài phạm vi, thuộc về v2 nếu cần sau này): auth, RBAC, JWT, audit log, Postgres, Qdrant, CI/CD, deploy cloud.

## 3. Cấu trúc thư mục

```
D:\Project\rag-chatbot-simple\
  app/
    ingest.py          # CLI: load -> split -> embed -> upsert Chroma
    chain.py           # LangChain retrieval chain (retriever + prompt + Ollama LLM)
    api.py             # FastAPI app: POST /chat
    config.py          # settings: chroma path, OLLAMA_BASE_URL, model name
  ui/
    streamlit_app.py   # gọi FastAPI /chat, render chat UI
  data/raw/             # tài liệu nguồn (.md/.docx/.pdf)
  chroma_db/             # persist dir (gitignore, mount volume)
  Dockerfile.api
  Dockerfile.ui
  docker-compose.yml
  requirements.txt
  README.md
  docs/engineering/{specs,plans}/   # spec + implementation plan của project này
  tests/
    test_ingest.py
    test_chat_api.py
```

## 4. Luồng chạy

1. `ollama pull qwen2.5:7b-instruct` (hoặc `3b-instruct` nếu máy yếu hơn) — chạy trên host, ngoài Docker.
2. `python app/ingest.py data/raw` — load `.md`/`.docx`/`.pdf`, chunk (`RecursiveCharacterTextSplitter`), embed bằng BGE-m3, upsert vào Chroma local.
3. `docker-compose up` — build & chạy container `api` (port 8000) và `ui` (port 8501), cả hai đọc `OLLAMA_BASE_URL` từ env để gọi Ollama trên host.
4. Streamlit gọi FastAPI `/chat` → LangChain retriever lấy top-k chunk từ Chroma → build prompt → Ollama sinh câu trả lời (stream) → trả về Streamlit.

## 5. Testing

Nhẹ, không theo TDD nghiêm ngặt 20-task như v2: smoke test cho `ingest.py` (đọc file, sinh đúng số chunk) và endpoint `/chat` (mock LLM response, kiểm tra flow retrieval → prompt → response).

## 6. Rủi ro & lưu ý đã biết

- Chroma persist dir phải mount volume trong `docker-compose.yml`, nếu không dữ liệu mất khi container restart.
- Ollama không nằm trong compose → README phải ghi rõ bước cài Ollama + pull model **trước khi** `docker-compose up`, nếu không container `api` sẽ không gọi được LLM.
- `num_ctx` mặc định của Ollama có thể thấp hơn giới hạn tối đa model hỗ trợ — cần set rõ trong Modelfile hoặc qua API options nếu muốn context dài hơn 2048.
- Đây không phải giải pháp production-grade (không auth/RBAC) — ghi rõ trong README là personal/demo project, khác mục tiêu portfolio "enterprise-safe" của v2.

## 7. Kết quả mong muốn (success criteria)

- Chạy được đầu-cuối trên máy cá nhân, không phụ thuộc quota bên ngoài nào nữa: `ollama pull <model>` → `python app/ingest.py data/raw` → `docker-compose up` → mở trình duyệt hỏi đáp ngay được.
- Câu trả lời bám sát tài liệu đã ingest (không bịa), có trích nguồn (tên file/chunk) để biết câu trả lời lấy từ đâu.
- Tốc độ chấp nhận được trên GPU hiện có (chấp nhận vài giây tới ~10-15s cho câu trả lời ngắn tuỳ model 3B/7B) — không cần streaming hoàn hảo, miễn không treo/timeout.
- `docker-compose up` là bước duy nhất cần nhớ để chạy lại toàn bộ app sau khi đã ingest — thể hiện tính đóng gói thật, không phải "chỉ chạy được trên máy tôi".
- Có ít nhất 1 bộ tài liệu thật để demo có ý nghĩa cá nhân (không bắt buộc phải là dữ liệu giả lập như v2).
- Không cần đạt chuẩn production/enterprise như v2 — mục tiêu là **chạy thật, ổn định, tự chủ 100% không phụ thuộc quota ngoài**.

## 8. Trở ngại / khó khăn dự kiến

1. GPU/VRAM giới hạn (6-8GB theo ghi chú v2) — model 7B quant có thể chậm hoặc không vừa VRAM; cần thử nghiệm thực tế trên máy, có phương án lùi về 3B nếu cần.
2. `num_ctx` mặc định của Ollama thường thấp hơn giới hạn model — nếu không set rõ trong Modelfile, câu trả lời có thể bị cắt ngữ cảnh dù đã ingest đủ tài liệu.
3. Container gọi Ollama trên host qua `host.docker.internal` hoạt động tốt trên Docker Desktop (Windows/Mac) nhưng cần thêm `extra_hosts` nếu sau này chạy trên Linux thật.
4. Hệ sinh thái LangChain đổi API khá nhanh giữa các version (`langchain-community`/`langchain-ollama` tách gói riêng) — cần pin version cụ thể trong `requirements.txt` để tránh lỗi import giữa chừng.
5. Không có bộ eval (RAGAS) như v2 — đánh giá "câu trả lời tốt" ở project này chủ yếu tự kiểm tra thủ công, không có số liệu đo được như v2.
6. Định dạng tài liệu ngoài `.md/.docx/.pdf` (vd ảnh scan cần OCR) sẽ không ingest được nếu không viết thêm loader.
7. Rủi ro lớn nhất không phải kỹ thuật mà là phạm vi: dễ bị cuốn theo thêm tính năng (như đã xảy ra ở v2) — cần giữ kỷ luật YAGNI đã chốt (không auth/RBAC/audit) để thực sự hoàn thành nhanh.

## 9. Tham khảo

- [dleelaprasad24/LLM-RAG-Chatbot](https://github.com/dleelaprasad24/LLM-RAG-Chatbot) — cấu trúc gần nhất (LangChain + Chroma + Streamlit + FastAPI + pluggable LLM).
- [tschechlovdev/rag_chatbot](https://github.com/tschechlovdev/rag_chatbot) — ví dụ LangChain + Ollama tối giản.
- [spatel1110/RAG-Chatbot-using-LLMs-and-LangChain](https://github.com/spatel1110/RAG-Chatbot-using-LLMs-and-LangChain) — FastAPI + LangChain + Streamlit + Ollama.
- YouTube: ["Finally a Local RAG That WORKS!!"](https://www.youtube.com/watch?v=c5jHhMXmXyo), ["FREE Local RAG Chatbot with Ollama - Streamlit and Langchain"](https://www.youtube.com/watch?v=kfbTZFAikcE).
