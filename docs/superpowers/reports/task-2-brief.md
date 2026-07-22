### Task 2: `vectorstore.py` — embedding + Chroma wiring dùng chung

**Files:**
- Create: `app/vectorstore.py`
- Test: `tests/test_vectorstore.py`

**Interfaces:**
- Consumes: `settings` (từ `app/config.py`, đã có).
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

Run: `python3 -m pytest tests/test_vectorstore.py -v`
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

Run: `python3 -m pytest tests/test_vectorstore.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add app/vectorstore.py tests/test_vectorstore.py
git commit -m "feat: embedding and Chroma vectorstore wiring"
```

## Global Constraints

- Embedding cố định `BAAI/bge-m3` qua `HuggingFaceEmbeddings`. Vector store: ChromaDB embedded, persist local.
- Mỗi task phải giữ `python3 -m pytest` xanh (test cũ + mới) trước khi commit.
- TDD nghiêm ngặt: viết test fail trước, code tối thiểu sau.

## Môi trường (đọc kỹ — khác thường)

- Bạn làm việc TRỰC TIẾP trong sandbox Linux tại `/tmp/rag-chatbot-simple` (KHÔNG phải qua Windows path). Dùng `mcp__workspace__bash` cho mọi lệnh (`cd /tmp/rag-chatbot-simple && ...`).
- Đây là git repo bình thường, hoạt động ổn định tại `/tmp` — không dùng đường dẫn `D:\...` hay `/sessions/.../mnt/Project/...` để chạy code/git/pytest (đường mount đó có lỗi filesystem không cho phép git tạo/xoá lock file, đã được orchestrator xử lý riêng bằng cách đồng bộ file sau mỗi task).
- Dùng `python3 -m pytest` (không phải `pytest` trực tiếp — có thể không có trong PATH).
- Cần cài package cho task này nếu chưa có: `pip install langchain-huggingface langchain-chroma langchain-chroma chromadb sentence-transformers` — các gói ML này có thể mất vài phút để cài, đó là bình thường.
- Viết report vào file này (đường dẫn Windows, dùng tool Write/Edit, không phải bash):
  `D:\Project\rag-chatbot-simple\docs\superpowers\reports\task-2-report.md`
  (Đây là 1 kết nối khác, ổn định cho việc ghi file — chỉ dùng cho brief/report, KHÔNG dùng để chạy code.)

Report phải gồm: (1) việc đã làm, (2) output pytest thật, (3) trạng thái cài đặt package, (4) **1 đoạn review tự đánh giá 4-8 câu** (đúng/thiếu/thừa so với brief, rủi ro cho task sau), (5) commit hash.

Trả lời ngắn gọn cho tôi: Status (DONE/DONE_WITH_CONCERNS/NEEDS_CONTEXT/BLOCKED), commit hash, 1 dòng tóm tắt test, concern (nếu có).
