# Fix pass — Important findings from final whole-branch review

Nguồn: `D:\Project\rag-chatbot-simple\docs\superpowers\reports\final-review.md`. 2 finding "Important" cần sửa, không có finding Critical.

## Fix A: `num_ctx` chưa set trên `ChatOllama` — rủi ro cắt ngữ cảnh âm thầm

`app/chain.py` hiện gọi `ChatOllama(base_url=..., model=...)` không set `num_ctx`, nên Ollama dùng mặc định 2048 — đúng rủi ro đã ghi trong spec mục 8 (trở ngại #2) nhưng chưa thực sự fix trong code.

**Sửa `app/config.py`:** thêm field `ollama_num_ctx: int = 4096` vào `Settings` (giữ nguyên các field khác).

**Sửa `app/chain.py`:** `get_llm()` truyền thêm `num_ctx=settings.ollama_num_ctx`:
```python
def get_llm() -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
    )
```

**Test (TDD — viết fail trước):** thêm vào `tests/test_config.py`:
```python
def test_settings_has_ollama_num_ctx_default():
    s = Settings(_env_file=None)
    assert s.ollama_num_ctx == 4096
```
Và thêm vào `tests/test_chain.py` (cần `from unittest.mock import patch` nếu chưa có):
```python
def test_get_llm_passes_num_ctx():
    from app.chain import get_llm
    with patch("app.chain.ChatOllama") as MockChatOllama:
        get_llm()
        MockChatOllama.assert_called_once_with(
            base_url="http://localhost:11434",
            model="qwen2.5:7b-instruct",
            num_ctx=4096,
        )
```

**Cập nhật `.env.example`:** thêm dòng `OLLAMA_NUM_CTX=4096`.

## Fix B: `requirements.txt` dùng chung cho cả 2 image Docker — image `ui` kéo theo torch/sentence-transformers/chromadb không cần thiết

Tách thành 2 file, `requirements.txt` gốc giữ nguyên (dùng cho local dev: chạy ingest + toàn bộ test suite):

**Tạo `requirements-api.txt`** (mọi thứ `app/` cần — LangChain, Chroma, embedding, FastAPI):
```
fastapi>=0.115,<1.0
uvicorn[standard]>=0.32,<1.0
langchain>=0.3,<0.4
langchain-community>=0.3,<0.4
langchain-ollama>=0.2,<0.3
langchain-chroma>=0.1,<0.2
langchain-huggingface>=0.1,<0.2
langchain-text-splitters>=0.3,<0.4
chromadb>=0.5,<0.6
sentence-transformers>=3.0,<4.0
python-docx>=1.1,<2.0
docx2txt>=0.8,<0.9
pypdf>=5.0,<6.0
pydantic-settings>=2.5,<3.0
```

**Tạo `requirements-ui.txt`** (chỉ Streamlit UI cần):
```
streamlit>=1.40,<2.0
requests>=2.32,<3.0
```

**Sửa `Dockerfile.api`:** đổi dòng `COPY requirements.txt .` / `RUN pip install ... -r requirements.txt` thành dùng `requirements-api.txt`.

**Sửa `Dockerfile.ui`:** đổi dòng tương ứng thành dùng `requirements-ui.txt`.

**Test (TDD — viết fail trước):** thêm vào `tests/test_docker_compose.py`:
```python
def test_dockerfile_api_installs_slim_api_requirements():
    content = open("Dockerfile.api", encoding="utf-8").read()
    assert "requirements-api.txt" in content
    assert "requirements.txt " not in content and not content.strip().endswith("requirements.txt")

def test_dockerfile_ui_installs_slim_ui_requirements_only():
    content = open("Dockerfile.ui", encoding="utf-8").read()
    assert "requirements-ui.txt" in content
    with open("requirements-ui.txt", encoding="utf-8") as f:
        ui_reqs = f.read()
    assert "torch" not in ui_reqs and "chromadb" not in ui_reqs and "sentence-transformers" not in ui_reqs
```

(Điều chỉnh assertion nếu cần cho khớp đúng nội dung Dockerfile bạn viết ra — miễn giữ đúng tinh thần: Dockerfile.api dùng file requirements slim riêng cho api, Dockerfile.ui dùng file slim riêng cho ui, không cái nào dùng `requirements.txt` gốc (đầy đủ) nữa.)

## Sau khi sửa cả 2 fix

Chạy toàn bộ suite: `python3 -m pytest -v` — phải xanh hết (20 test cũ + 4 test mới = 24).

Commit (1 commit gộp cả 2 fix, hoặc 2 commit riêng — tuỳ bạn, miễn message rõ ràng):
```bash
git add -A
git commit -m "fix: set Ollama num_ctx explicitly, slim Docker requirements per service"
```

## Môi trường

- `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash`, git đã có 8 commit trước, đừng re-init.
- Report (Write tool, đường dẫn Windows):
  `D:\Project\rag-chatbot-simple\docs\superpowers\reports\fix-1-report.md`
  Gồm: việc đã sửa, pytest output đầy đủ (24 test), **đoạn review tự đánh giá 4-8 câu** (2 fix có thực sự giải quyết đúng finding không, còn rủi ro gì không), commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary (X/24), concern.
