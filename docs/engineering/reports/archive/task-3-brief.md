### Task 3: `ingest.py` — loaders, splitter, ingest CLI

**Files:**
- Create: `app/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `get_vectorstore` (từ `app/vectorstore.py`, đã có).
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

Run: `python3 -m pytest tests/test_ingest.py -v`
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

Run: `python3 -m pytest tests/test_ingest.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add app/ingest.py tests/test_ingest.py
git commit -m "feat: document loaders, splitter, ingest CLI"
```

## Global Constraints

- Mỗi task phải giữ `python3 -m pytest` xanh (test cũ + mới, chạy toàn bộ `python3 -m pytest -v` trước khi commit) trước khi commit.
- TDD nghiêm ngặt: viết test fail trước, code tối thiểu sau.

## Môi trường

- Làm việc trong `/tmp/rag-chatbot-simple` qua `mcp__workspace__bash` (git repo đã có Task 1+2, KHÔNG re-init). KHÔNG dùng đường dẫn Windows/`/sessions/.../mnt/...` để chạy code/git — mount đó lỗi filesystem không cho git tạo/xoá lock file.
- Dùng `python3 -m pytest` (không phải `pytest` trực tiếp).
- Cần cài thêm nếu chưa có: `pip install python-docx docx2txt pypdf langchain-text-splitters langchain-community`.
- Viết report (dùng tool Write, đường dẫn Windows — chỉ dùng cho brief/report, không chạy code ở đây):
  `D:\Project\rag-chatbot-simple\docs\engineering\reports\task-3-report.md`

Report gồm: (1) việc đã làm, (2) output pytest thật, (3) trạng thái cài đặt package, (4) **đoạn review tự đánh giá 4-8 câu**, (5) commit hash.

Trả lời ngắn gọn: Status, commit hash, 1 dòng test summary, concern.
