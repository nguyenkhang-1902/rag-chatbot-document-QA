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
