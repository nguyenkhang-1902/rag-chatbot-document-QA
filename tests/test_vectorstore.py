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
