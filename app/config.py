from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="")

    chroma_path: str = "chroma_db"
    chroma_collection: str = "documents"
    # CANH BAO: doi gia tri nay bat buoc phai chay lai `ingest(force=True)`
    # (hoac `python -m app.ingest data/raw --force`) de re-embed TOAN BO du
    # lieu - vector cu (tinh tu model CU) khong so sanh duoc voi vector moi,
    # tron lan 2 khong gian embedding se lam retrieval sai lech ma khong co
    # loi bao. Xem canh bao runtime tuong ung o app/vectorstore.py::get_embeddings().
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

    # Confidence-gated reranker (2026-07-25, xem risk-assessment-report.md
    # muc "R2"): p95 latency do that tang ~3 lan khi bat reranker (5.09s ->
    # 15.70s) vi CrossEncoder chay CPU cho moi cau hoi, du dense retrieval
    # nhieu luc da du tin cay. Neu dat (khac None) VA use_reranker=True: chi
    # thuc su goi reranker khi top-1 dense confidence < nguong nay (tin hieu
    # dense yeu/mo ho, dang can reranker phan biet ky hon) - confidence cao
    # thi bo qua reranker, dung thang ket qua hybrid (nhanh hon, tiet kiem
    # dung khi retrieval da ro rang). Mac dinh None = GIU NGUYEN hanh vi cu
    # (luon rerank khi use_reranker=True) - chua co du lieu that de hieu
    # chinh nguong (can chay tren may co Ollama/BGE-m3/reranker that, xem
    # scripts/eval_zalo_recall.py --restart de do lai Recall/MRR sau khi
    # bat), KHONG doan dai 1 con so chua kiem chung lam mac dinh.
    reranker_gate_threshold: float | None = None

    # Semantic cache (xem app/semantic_cache.py): mac dinh BAT, RAM-only.
    use_semantic_cache: bool = True
    semantic_cache_threshold: float = 0.95
    semantic_cache_max_entries: int = 500
    # Luoi an toan thu 2 (xem app/semantic_cache.py) - None = tat TTL, giu
    # hanh vi cu (chi het han khi max_entries day hoac clear_semantic_cache()).
    semantic_cache_ttl_seconds: float | None = 4 * 60 * 60

    # Xac thuc co ban cho endpoint quan tri POST /admin/reindex (xem
    # app/api.py) qua header X-Admin-Api-Key. None = TAT (endpoint mo, giu
    # hanh vi cu cho dev/test khong can setup them) - dat gia tri qua .env
    # (ADMIN_API_KEY=...) khi trien khai that, tranh ai cung goi duoc.
    admin_api_key: str | None = None

settings = Settings()
