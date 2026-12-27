import pytest
from unittest.mock import patch
from app.vectorstore import get_embeddings, get_vectorstore, reset_vectorstore_cache


@pytest.fixture(autouse=True)
def _reset_cache():
    # Cache o cap module (production) co the ro ri giua cac test neu khong
    # reset - vd test truoc goi get_embeddings() that se khien test sau
    # (mock HuggingFaceEmbeddings, ky vong duoc goi) fail vi trung cache.
    reset_vectorstore_cache()
    yield
    reset_vectorstore_cache()


def test_get_embeddings_uses_configured_model_name():
    with patch("app.vectorstore.HuggingFaceEmbeddings") as MockEmb, \
         patch("app.vectorstore.resolve_device", return_value="cpu"):
        get_embeddings()
        MockEmb.assert_called_once_with(model_name="BAAI/bge-m3", model_kwargs={"device": "cpu"})

def test_get_embeddings_uses_cuda_device_when_available():
    with patch("app.vectorstore.HuggingFaceEmbeddings") as MockEmb, \
         patch("app.vectorstore.resolve_device", return_value="cuda"):
        get_embeddings()
        MockEmb.assert_called_once_with(model_name="BAAI/bge-m3", model_kwargs={"device": "cuda"})

def test_get_embeddings_caches_single_instance_across_calls():
    with patch("app.vectorstore.HuggingFaceEmbeddings") as MockEmb:
        first = get_embeddings()
        second = get_embeddings()

        MockEmb.assert_called_once()  # khong tao instance moi o lan goi thu 2
        assert first is second

def test_reset_vectorstore_cache_forces_new_embeddings_instance():
    with patch("app.vectorstore.HuggingFaceEmbeddings") as MockEmb:
        get_embeddings()
        reset_vectorstore_cache()
        get_embeddings()

        assert MockEmb.call_count == 2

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

def test_get_vectorstore_with_explicit_embeddings_bypasses_cache(tmp_path, monkeypatch):
    # Truyen embeddings tuong minh 2 lan lien tiep phai ra 2 instance
    # Chroma KHAC nhau (khong dung cache production) - tranh test/nguoi
    # dung dung FakeEmbeddings vo tinh bi "dinh" vao cache that.
    monkeypatch.setattr("app.vectorstore.settings.chroma_path", str(tmp_path))
    first = get_vectorstore(embeddings=FakeEmbeddings())
    second = get_vectorstore(embeddings=FakeEmbeddings())

    assert first is not second

def test_get_vectorstore_without_embeddings_caches_single_instance(tmp_path, monkeypatch):
    monkeypatch.setattr("app.vectorstore.settings.chroma_path", str(tmp_path))
    with patch("app.vectorstore.HuggingFaceEmbeddings"):
        first = get_vectorstore()
        second = get_vectorstore()

    assert first is second

def test_get_embeddings_warns_when_model_changes_without_reset(monkeypatch, caplog):
    with patch("app.vectorstore.HuggingFaceEmbeddings"):
        monkeypatch.setattr("app.vectorstore.settings.embedding_model", "model-a")
        get_embeddings()

        monkeypatch.setattr("app.vectorstore.settings.embedding_model", "model-b")
        with caplog.at_level("WARNING", logger="app.vectorstore"):
            get_embeddings()  # van tra ve instance CU, chi canh bao

        assert any("model-a" in r.getMessage() and "model-b" in r.getMessage() for r in caplog.records)

def test_get_embeddings_no_warning_when_model_unchanged(monkeypatch, caplog):
    with patch("app.vectorstore.HuggingFaceEmbeddings"):
        monkeypatch.setattr("app.vectorstore.settings.embedding_model", "model-a")
        with caplog.at_level("WARNING", logger="app.vectorstore"):
            get_embeddings()
            get_embeddings()

        assert caplog.records == []

def test_get_vectorstore_warns_when_chroma_path_changes_without_reset(tmp_path, monkeypatch, caplog):
    path_a, path_b = str(tmp_path / "a"), str(tmp_path / "b")
    with patch("app.vectorstore.HuggingFaceEmbeddings"):
        monkeypatch.setattr("app.vectorstore.settings.chroma_path", path_a)
        get_vectorstore()

        monkeypatch.setattr("app.vectorstore.settings.chroma_path", path_b)
        with caplog.at_level("WARNING", logger="app.vectorstore"):
            get_vectorstore()  # van tra ve instance CU (tro ve path_a), chi canh bao

        assert any(path_a in r.getMessage() and path_b in r.getMessage() for r in caplog.records)
