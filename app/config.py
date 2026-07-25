from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="")

    chroma_path: str = "chroma_db"
    chroma_collection: str = "documents"
    embedding_model: str = "BAAI/bge-m3"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_num_ctx: int = 4096
    retriever_top_k: int = 4

    # Hybrid search (Case moi - xem app/hybrid_retriever.py): BM25 + dense
    # qua RRF, mac dinh BAT vi la cai thien khong doi ("BM25 khong tim
    # duoc gi" van fallback ve dense binh thuong, khong lam mat ket qua).
    use_hybrid_search: bool = True
    hybrid_fetch_k: int = 20  # so ung vien lay tu MOI nhanh (BM25/dense) truoc khi fuse RRF, phai >= retriever_top_k

    # Reranker (xem app/reranker.py): mac dinh TAT - can torch + tai model
    # tu HuggingFace, chi bat khi user thuc su can (chay tren may co du
    # tai nguyen), khong ep tat ca deployment phai co torch.
    use_reranker: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_top_k: int = 4  # so chunk giu lai SAU rerank (thuong = retriever_top_k)

    # Semantic cache (xem app/semantic_cache.py): mac dinh BAT, RAM-only.
    use_semantic_cache: bool = True
    semantic_cache_threshold: float = 0.95
    semantic_cache_max_entries: int = 500

settings = Settings()
