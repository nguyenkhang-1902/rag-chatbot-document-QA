### Task 1: Scaffolding — cấu trúc thư mục, `requirements.txt`, `pyproject.toml`, `Settings`

**Files:**
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `requirements.txt`
- Create: `pyproject.toml`
- Create: `tests/__init__.py`
- Create: `data/raw/.gitkeep`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Settings` (pydantic-settings) với field `chroma_path: str = "chroma_db"`, `chroma_collection: str = "documents"`, `embedding_model: str = "BAAI/bge-m3"`, `ollama_base_url: str = "http://localhost:11434"`, `ollama_model: str = "qwen2.5:7b-instruct"`, `retriever_top_k: int = 4`; singleton `settings = Settings()`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
from app.config import Settings

def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.chroma_path == "chroma_db"
    assert s.chroma_collection == "documents"
    assert s.embedding_model == "BAAI/bge-m3"
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.ollama_model == "qwen2.5:7b-instruct"
    assert s.retriever_top_k == 4

def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    s = Settings(_env_file=None)
    assert s.ollama_model == "qwen2.5:3b-instruct"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/__init__.py
```

```python
# app/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="")

    chroma_path: str = "chroma_db"
    chroma_collection: str = "documents"
    embedding_model: str = "BAAI/bge-m3"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    retriever_top_k: int = 4

settings = Settings()
```

```
# requirements.txt
fastapi>=0.115,<1.0
uvicorn[standard]>=0.32,<1.0
streamlit>=1.40,<2.0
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
requests>=2.32,<3.0
pyyaml>=6.0,<7.0
pytest>=8.0,<9.0
httpx>=0.27,<1.0
```

```toml
# pyproject.toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

```
# tests/__init__.py
```

```
# data/raw/.gitkeep
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pip install -r requirements.txt && pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add app/__init__.py app/config.py requirements.txt pyproject.toml tests/__init__.py tests/test_config.py data/raw/.gitkeep
git commit -m "feat: scaffold project, Settings, requirements"
```

## Global Constraints (từ plan, áp dụng cho mọi task)

- Không có auth/RBAC/JWT/audit log/Postgres/Qdrant — ngoài phạm vi.
- Ollama chạy native trên host, không nằm trong docker-compose.
- Embedding cố định `BAAI/bge-m3` qua `HuggingFaceEmbeddings`.
- Vector store: ChromaDB embedded, persist local.
- Mỗi task phải giữ `pytest` xanh (test cũ + mới) trước khi commit.
- TDD nghiêm ngặt: viết test fail trước, code tối thiểu sau.
- Testing nhẹ — dùng fake/mock để tránh phụ thuộc Ollama/model thật khi chạy `pytest`.

Lưu ý môi trường: Python trong sandbox là 3.10 (plan ghi 3.11, không phải vấn đề chặn — dùng bản có sẵn). `pip install` có thể mất thời gian do tải `sentence-transformers`/`torch`/`chromadb`.
