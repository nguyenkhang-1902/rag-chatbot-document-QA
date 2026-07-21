# RAG Chatbot Simple Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây RAG chatbot cá nhân chạy 100% free/local — LangChain + ChromaDB (embedded) + Ollama (native host) + FastAPI + Streamlit, đóng gói phần app (không gồm Ollama) bằng docker-compose.

**Architecture:** Hai module lõi tách biệt trách nhiệm rõ ràng — `app/vectorstore.py` (embedding + Chroma, dùng chung) và `app/ingest.py` (load → split → index, chạy qua CLI) ở nhánh ingestion; `app/chain.py` (LangChain LCEL retrieval chain) và `app/api.py` (FastAPI `/chat`) ở nhánh inference; `ui/streamlit_app.py` là client HTTP gọi FastAPI, không truy cập trực tiếp Chroma/Ollama. Không có auth/RBAC/DB — phạm vi tối giản theo spec.

**Tech Stack:** Python 3.11, FastAPI, Streamlit, LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`), `langchain-huggingface` (BGE-m3 embedding), `langchain-chroma` (ChromaDB embedded), `langchain-ollama` (ChatOllama), `pydantic-settings`, pytest, Docker + docker-compose.

## Global Constraints

- Không có auth/RBAC/JWT/audit log/Postgres/Qdrant — ngoài phạm vi (spec mục 2, đã chốt qua brainstorming).
- Ollama chạy native trên host, **không** nằm trong `docker-compose.yml`; container gọi qua `OLLAMA_BASE_URL=http://host.docker.internal:11434` (spec mục 2, mục 6).
- Embedding cố định `BAAI/bge-m3` qua `HuggingFaceEmbeddings` — không đổi model (spec mục 2).
- Vector store: ChromaDB embedded, persist local, không service riêng (spec mục 2).
- Mỗi task phải giữ `pytest` xanh (test cũ + mới) trước khi commit.
- TDD nghiêm ngặt: viết test fail trước, code tối thiểu sau, trong mọi task có code.
- Pin version trong `requirements.txt` theo compatible-release (`>=x.y,<x.(y+1)` hoặc `<(x+1).0`) để tránh breaking change giữa các gói LangChain đang tách nhanh (spec mục 8, trở ngại #4).
- Testing nhẹ, không theo TDD 20-task nghiêm ngặt như project v2 (spec mục 5) — chỉ test hành vi có ý nghĩa, dùng fake/mock để tránh phụ thuộc Ollama/model thật khi chạy `pytest`.

---

## Project layout (đích đến sau Task 8)

```
D:\Project\rag-chatbot-simple\
  app/
    __init__.py
    config.py
    vectorstore.py
    ingest.py
    chain.py
    api.py
  ui/
    streamlit_app.py
  data/raw/.gitkeep
  chroma_db/              # tạo lúc runtime, gitignore
  tests/
    __init__.py
    test_config.py
    test_vectorstore.py
    test_ingest.py
    test_chain.py
    test_api.py
    test_streamlit_app.py
    test_docker_compose.py
  Dockerfile.api
  Dockerfile.ui
  docker-compose.yml
  requirements.txt
  pyproject.toml
  .env.example
  .gitignore
  README.md
```

---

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
git init  # nếu chưa có repo
git add app/__init__.py app/config.py requirements.txt pyproject.toml tests/__init__.py tests/test_config.py data/raw/.gitkeep
git commit -m "feat: scaffold project, Settings, requirements"
```

---

### Task 2: `vectorstore.py` — embedding + Chroma wiring dùng chung

**Files:**
- Create: `app/vectorstore.py`
- Test: `tests/test_vectorstore.py`

**Interfaces:**
- Consumes: `settings` (Task 1).
- Produces: `get_embeddings() -> HuggingFaceEmbeddings`, `get_vectorstore(embeddings=None) -> Chroma`. Dùng chung bởi `app/ingest.py` (Task 3) để upsert và `app/chain.py` (Task 4) để tạo retriever.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_vectorstore.py
from unittest.mock import patch
from app.vectorstore import get_embeddings, get_vectorstore

def test_get_embeddings_uses_configured_model_name():
    with patch("app.vectorstore.HuggingFaceEmbeddings") as MockEmb:
        get_embeddings()
        MockEmb.assert_called_once_with(model_name="BAAI/bge-m3")

class FakeEmbeddings:
    """Embedding giả, tránh tải model thật (BGE-m3) khi chạy test."""
    def embed_documents(self, texts):
        return [[float(len(t) % 5), 0.1, 0.2] for t in texts]
    def embed_query(self, text):
        return [float(len(text) % 5), 0.1, 0.2]

def test_get_vectorstore_add_and_search_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr("app.vectorstore.settings.chroma_path", str(tmp_path))
    store = get_vectorstore(embeddings=FakeEmbeddings())

    store.add_texts(["chính sách nghỉ phép 12 ngày"], metadatas=[{"source": "hr/leave.md"}])
    results = store.similarity_search("nghỉ phép", k=1)

    assert len(results) == 1
    assert results[0].metadata["source"] == "hr/leave.md"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vectorstore.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.vectorstore'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/vectorstore.py
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import settings

def get_embeddings() -> HuggingFaceEmbeddings:
    """Embedding đa ngôn ngữ (Việt + Anh) qua BGE-m3, dùng chung cho ingest và truy vấn."""
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)

def get_vectorstore(embeddings=None) -> Chroma:
    """Chroma persist local tại settings.chroma_path."""
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=settings.chroma_path,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vectorstore.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add app/vectorstore.py tests/test_vectorstore.py
git commit -m "feat: embedding and Chroma vectorstore wiring"
```

---

### Task 3: `ingest.py` — loaders, splitter, ingest CLI

**Files:**
- Create: `app/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `get_vectorstore` (Task 2).
- Produces: `LOADER_REGISTRY: dict[str, Callable]`, `load_documents(root_dir: str) -> list[Document]`, `split_documents(documents, chunk_size=800, chunk_overlap=100) -> list[Document]`, `ingest(root_dir: str) -> dict {"files_loaded": int, "chunks_indexed": int}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ingest.py
import docx
from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.ingest import LOADER_REGISTRY, load_documents, split_documents, ingest

def test_loader_registry_has_md_docx_pdf():
    assert set(LOADER_REGISTRY.keys()) == {".md", ".docx", ".pdf"}

def test_load_documents_reads_markdown_and_tags_source(tmp_path):
    (tmp_path / "leave.md").write_text("# Nghỉ phép\n12 ngày/năm.", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert len(docs) == 1
    assert "12 ngày/năm" in docs[0].page_content
    assert docs[0].metadata["source"] == "leave.md"

def test_load_documents_reads_docx(tmp_path):
    d = docx.Document()
    d.add_paragraph("Chính sách lương: trả vào ngày 5 hàng tháng.")
    d.save(str(tmp_path / "pay.docx"))
    docs = load_documents(str(tmp_path))
    assert any("trả vào ngày 5" in doc.page_content for doc in docs)

def test_load_documents_skips_unsupported_extension(tmp_path):
    (tmp_path / "notes.txt").write_text("not supported", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert docs == []

def test_split_documents_splits_long_text_and_keeps_metadata():
    long_doc = Document(page_content="câu. " * 500, metadata={"source": "x.md"})
    chunks = split_documents([long_doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "x.md" for chunk in chunks)

def test_ingest_reports_files_and_chunks(tmp_path, monkeypatch):
    (tmp_path / "leave.md").write_text("Nghỉ phép 12 ngày mỗi năm.", encoding="utf-8")

    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]
        def embed_query(self, text):
            return [0.1, 0.2, 0.3]

    fake_store = Chroma(
        collection_name="test",
        embedding_function=FakeEmbeddings(),
        persist_directory=str(tmp_path / "chroma_db"),
    )
    monkeypatch.setattr("app.ingest.get_vectorstore", lambda: fake_store)

    report = ingest(str(tmp_path))

    assert report["files_loaded"] == 1
    assert report["chunks_indexed"] >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.ingest'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/ingest.py
import os
import sys

from langchain_community.document_loaders import TextLoader, Docx2txtLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.vectorstore import get_vectorstore

def _load_md(path: str):
    return TextLoader(path, encoding="utf-8").load()

def _load_docx(path: str):
    return Docx2txtLoader(path).load()

def _load_pdf(path: str):
    return PyPDFLoader(path).load()

LOADER_REGISTRY = {".md": _load_md, ".docx": _load_docx, ".pdf": _load_pdf}

def load_documents(root_dir: str) -> list:
    """Đọc đệ quy mọi file .md/.docx/.pdf trong root_dir, gắn metadata source =
    đường dẫn tương đối để phục vụ trích dẫn."""
    documents = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in sorted(filenames):
            ext = os.path.splitext(filename)[1].lower()
            loader_fn = LOADER_REGISTRY.get(ext)
            if loader_fn is None:
                continue
            file_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(file_path, root_dir).replace(os.sep, "/")
            for doc in loader_fn(file_path):
                doc.metadata["source"] = rel_path
                documents.append(doc)
    return documents

def split_documents(documents: list, chunk_size: int = 800, chunk_overlap: int = 100) -> list:
    """Chia document thành chunk chồng lấn, giữ nguyên metadata (source) cho mỗi chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)

def ingest(root_dir: str) -> dict:
    """CLI entrypoint: load -> split -> upsert vào Chroma."""
    documents = load_documents(root_dir)
    chunks = split_documents(documents)
    if chunks:
        get_vectorstore().add_documents(chunks)
    return {"files_loaded": len(documents), "chunks_indexed": len(chunks)}

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    report = ingest(root)
    print(f"Đã load {report['files_loaded']} tài liệu, index {report['chunks_indexed']} chunk vào Chroma.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add app/ingest.py tests/test_ingest.py
git commit -m "feat: document loaders, splitter, ingest CLI"
```

---

### Task 4: `chain.py` — LangChain LCEL retrieval chain + `answer()`

**Files:**
- Create: `app/chain.py`
- Test: `tests/test_chain.py`

**Interfaces:**
- Consumes: `get_vectorstore` (Task 2), `settings` (Task 1).
- Produces: `format_docs(docs: list[Document]) -> str`, `get_llm() -> ChatOllama`, `build_chain(retriever, llm) -> Runnable` (trả về dict `{"context": list[Document], "question": str, "answer": str}` khi `.invoke(question: str)`), `answer(question: str) -> dict {"answer": str, "sources": list[str]}`. Dùng bởi `app/api.py` (Task 5).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_chain.py
from langchain_core.runnables import RunnableLambda
from langchain_community.llms.fake import FakeListLLM
from langchain_core.documents import Document

from app.chain import format_docs, build_chain, answer

def test_format_docs_includes_source_prefix():
    docs = [Document(page_content="12 ngày/năm", metadata={"source": "hr/leave.md"})]
    result = format_docs(docs)
    assert "[hr/leave.md]" in result
    assert "12 ngày/năm" in result

def test_build_chain_returns_answer_and_context():
    fake_docs = [Document(page_content="12 ngày/năm", metadata={"source": "hr/leave.md"})]
    fake_retriever = RunnableLambda(lambda q: fake_docs)
    fake_llm = FakeListLLM(responses=["Nhân viên được nghỉ 12 ngày/năm."])

    chain = build_chain(fake_retriever, fake_llm)
    result = chain.invoke("Chính sách nghỉ phép là gì?")

    assert result["answer"] == "Nhân viên được nghỉ 12 ngày/năm."
    assert result["context"] == fake_docs

def test_answer_returns_sorted_unique_sources(monkeypatch):
    fake_docs = [
        Document(page_content="a", metadata={"source": "hr/leave.md"}),
        Document(page_content="b", metadata={"source": "hr/leave.md"}),
        Document(page_content="c", metadata={"source": "legal/nda.md"}),
    ]

    class FakeStore:
        def as_retriever(self, search_kwargs=None):
            return RunnableLambda(lambda q: fake_docs)

    monkeypatch.setattr("app.chain.get_vectorstore", lambda: FakeStore())
    monkeypatch.setattr("app.chain.get_llm", lambda: FakeListLLM(responses=["Trả lời mẫu."]))

    result = answer("câu hỏi bất kỳ")

    assert result["answer"] == "Trả lời mẫu."
    assert result["sources"] == ["hr/leave.md", "legal/nda.md"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_chain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.chain'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/chain.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama

from app.config import settings
from app.vectorstore import get_vectorstore

PROMPT = ChatPromptTemplate.from_template(
    "Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu được cung cấp dưới đây. "
    "Chỉ dùng thông tin trong context, nếu không có thông tin hãy nói rõ là không tìm thấy "
    "trong tài liệu. Trả lời bằng ngôn ngữ của câu hỏi.\n\n"
    "Context:\n{context}\n\nCâu hỏi: {question}\nTrả lời:"
)

def format_docs(docs: list) -> str:
    """Ghép nội dung chunk kèm nguồn để đưa vào prompt, phục vụ trích dẫn."""
    return "\n\n".join(f"[{doc.metadata.get('source', '?')}] {doc.page_content}" for doc in docs)

def get_llm() -> ChatOllama:
    return ChatOllama(base_url=settings.ollama_base_url, model=settings.ollama_model)

def build_chain(retriever, llm):
    """LCEL chain: retrieve 1 lần, trả về {'context', 'question', 'answer'} để vừa sinh
    câu trả lời vừa lấy được nguồn trích dẫn mà không phải gọi retriever 2 lần."""
    return RunnableParallel(context=retriever, question=RunnablePassthrough()) | RunnablePassthrough.assign(
        answer=(
            (lambda x: {"context": format_docs(x["context"]), "question": x["question"]})
            | PROMPT
            | llm
            | StrOutputParser()
        )
    )

def answer(question: str) -> dict:
    """Trả lời + danh sách nguồn trích dẫn duy nhất, đã sắp xếp. Dùng cho FastAPI /chat."""
    store = get_vectorstore()
    retriever = store.as_retriever(search_kwargs={"k": settings.retriever_top_k})
    chain = build_chain(retriever, get_llm())
    result = chain.invoke(question)
    sources = sorted({doc.metadata.get("source", "?") for doc in result["context"]})
    return {"answer": result["answer"], "sources": sources}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_chain.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add app/chain.py tests/test_chain.py
git commit -m "feat: LCEL retrieval chain with single-pass citation"
```

---

### Task 5: `api.py` — FastAPI `/chat` + `/health`

**Files:**
- Create: `app/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `answer` (Task 4, imported as `chain_answer`).
- Produces: FastAPI `app` với `GET /health -> {"status": "ok"}`, `POST /chat` nhận `{"question": str}` trả `{"answer": str, "sources": list[str]}`. Dùng bởi `Dockerfile.api` (Task 7).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_api.py
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)

def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

def test_chat_returns_answer_and_sources():
    fake_result = {"answer": "12 ngày/năm.", "sources": ["hr/leave.md"]}
    with patch("app.api.chain_answer", return_value=fake_result) as mock_answer:
        resp = client.post("/chat", json={"question": "Chính sách nghỉ phép?"})

    assert resp.status_code == 200
    assert resp.json() == fake_result
    mock_answer.assert_called_once_with("Chính sách nghỉ phép?")

def test_chat_rejects_missing_question():
    resp = client.post("/chat", json={})
    assert resp.status_code == 422
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.api'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/api.py
from fastapi import FastAPI
from pydantic import BaseModel

from app.chain import answer as chain_answer

app = FastAPI(title="RAG Chatbot Simple")

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    result = chain_answer(request.question)
    return ChatResponse(**result)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add app/api.py tests/test_api.py
git commit -m "feat: FastAPI /chat and /health endpoints"
```

---

### Task 6: `ui/streamlit_app.py` — chat UI gọi FastAPI

**Files:**
- Create: `ui/streamlit_app.py`
- Test: `tests/test_streamlit_app.py`

**Interfaces:**
- Consumes: FastAPI `/chat` (Task 5) qua HTTP, env `API_URL` (mặc định `http://localhost:8000`).
- Produces: Streamlit app hiển thị chat, gọi `requests.post(f"{API_URL}/chat", ...)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_streamlit_app.py
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

class FakeResponse:
    def __init__(self, payload):
        self._payload = payload
    def raise_for_status(self):
        pass
    def json(self):
        return self._payload

def test_chat_flow_renders_answer_and_sources():
    at = AppTest.from_file("ui/streamlit_app.py")
    at.run()

    fake_response = FakeResponse({"answer": "12 ngày/năm.", "sources": ["hr/leave.md"]})
    with patch("ui.streamlit_app.requests.post", return_value=fake_response):
        at.chat_input[0].set_value("Chính sách nghỉ phép là gì?").run()

    last_message = at.chat_message[-1].markdown[0].value
    assert "12 ngày/năm." in last_message
    assert "hr/leave.md" in last_message
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_streamlit_app.py -v`
Expected: FAIL with `FileNotFoundError` hoặc `ModuleNotFoundError` (chưa có `ui/streamlit_app.py`)

- [ ] **Step 3: Write minimal implementation**

```python
# ui/streamlit_app.py
import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Chatbot cá nhân")
st.title("RAG Chatbot cá nhân")
st.caption(
    "Chatbot trả lời dựa trên tài liệu đã ingest. Đây là project cá nhân/demo, "
    "không phải tư vấn chính thức."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Nhập câu hỏi về tài liệu của bạn...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            resp = requests.post(f"{API_URL}/chat", json={"question": question}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            sources = ", ".join(data["sources"]) if data["sources"] else "không có"
            content = f"{data['answer']}\n\n*Nguồn: {sources}*"
        except requests.RequestException as exc:
            content = f"Lỗi khi gọi API: {exc}"
        st.markdown(content)

    st.session_state.messages.append({"role": "assistant", "content": content})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_streamlit_app.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add ui/streamlit_app.py tests/test_streamlit_app.py
git commit -m "feat: Streamlit chat UI calling FastAPI /chat"
```

---

### Task 7: Docker packaging — `Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml`

**Files:**
- Create: `Dockerfile.api`
- Create: `Dockerfile.ui`
- Create: `docker-compose.yml`
- Test: `tests/test_docker_compose.py`

**Interfaces:**
- Consumes: `app/api.py` (Task 5), `ui/streamlit_app.py` (Task 6), `requirements.txt` (Task 1).
- Produces: 2 image Docker (`api`, `ui`) build qua `docker-compose up`; Ollama **không** có service riêng, container `api` gọi `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_docker_compose.py
import yaml

def test_docker_compose_defines_only_api_and_ui_services():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert set(config["services"].keys()) == {"api", "ui"}
    assert "ollama" not in config["services"]

def test_api_service_configured_for_host_ollama():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    api_env = config["services"]["api"]["environment"]
    assert "OLLAMA_BASE_URL=http://host.docker.internal:11434" in api_env
    assert config["services"]["api"]["extra_hosts"] == ["host.docker.internal:host-gateway"]

def test_ui_service_points_to_api_service():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert config["services"]["ui"]["environment"] == ["API_URL=http://api:8000"]
    assert config["services"]["ui"]["depends_on"] == ["api"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_docker_compose.py -v`
Expected: FAIL with `FileNotFoundError: [Errno 2] No such file or directory: 'docker-compose.yml'`

- [ ] **Step 3: Write minimal implementation**

```dockerfile
# Dockerfile.api
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

```dockerfile
# Dockerfile.ui
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ui/ ./ui/

EXPOSE 8501
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
```

```yaml
# docker-compose.yml
services:
  api:
    build:
      context: .
      dockerfile: Dockerfile.api
    ports:
      - "8000:8000"
    environment:
      - OLLAMA_BASE_URL=http://host.docker.internal:11434
      - CHROMA_PATH=/data/chroma_db
    volumes:
      - ./chroma_db:/data/chroma_db
    extra_hosts:
      - "host.docker.internal:host-gateway"

  ui:
    build:
      context: .
      dockerfile: Dockerfile.ui
    ports:
      - "8501:8501"
    environment:
      - API_URL=http://api:8000
    depends_on:
      - api
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_docker_compose.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add Dockerfile.api Dockerfile.ui docker-compose.yml tests/test_docker_compose.py
git commit -m "feat: Docker packaging for api+ui, Ollama stays on host"
```

---

### Task 8: Docs & config cuối — `README.md`, `.env.example`, `.gitignore`

**Files:**
- Create: `README.md`
- Create: `.env.example`
- Create: `.gitignore`

**Interfaces:**
- Consumes: toàn bộ Task 1-7 (mô tả cách chạy).
- Produces: hướng dẫn setup đầu-cuối cho người khác (hoặc chính bạn sau này) chạy lại được toàn bộ project.

Task này không có code cần test (chỉ tài liệu + cấu hình) — viết trực tiếp rồi commit.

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
```

- [ ] **Step 3: Write `README.md`**

```markdown
# RAG Chatbot Simple

Personal RAG chatbot chạy hoàn toàn local/free: LangChain + Chroma + Ollama + Streamlit + FastAPI, đóng gói phần app bằng Docker.

## Yêu cầu
- [Ollama](https://ollama.com) cài trên máy (chạy native, không nằm trong Docker).
- Docker + Docker Compose.
- Python 3.11 (để chạy script ingest ngoài Docker).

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

## Cấu hình
Copy `.env.example` thành `.env` để chỉnh model, đường dẫn Chroma, top-k retriever, v.v.

## Giới hạn đã biết
- Không có auth/RBAC — project cá nhân/demo, không phải hệ thống production (khác v2).
- `num_ctx` mặc định của Ollama có thể thấp hơn giới hạn model — chỉnh qua Modelfile nếu cần context dài hơn.
- `host.docker.internal` hoạt động sẵn trên Docker Desktop (Windows/Mac); trên Linux cần Docker Engine ≥ 20.10 (đã cấu hình `extra_hosts` trong `docker-compose.yml`).
- Không có bộ eval (RAGAS) như v2 — đánh giá chất lượng câu trả lời chủ yếu thủ công.
```

- [ ] **Step 4: Verify full test suite still green**

Run: `pytest -v`
Expected: tất cả test từ Task 1-7 PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md .env.example .gitignore
git commit -m "docs: README, env example, gitignore"
```
