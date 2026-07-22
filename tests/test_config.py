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

def test_settings_has_ollama_num_ctx_default():
    s = Settings(_env_file=None)
    assert s.ollama_num_ctx == 4096
