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
