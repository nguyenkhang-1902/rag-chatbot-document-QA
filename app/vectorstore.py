from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import settings
from app.device import resolve_device

# Cache instance BGE-m3/Chroma o cap module - PHAT HIEN THUC TE (2026-07-24,
# xem docs/engineering/reports/technical-reports/retrieval-serving-optimization-report.md): truoc day get_embeddings()/get_vectorstore() tao MOI
# HuggingFaceEmbeddings (tai lai toan bo BGE-m3 tu dau) o MOI lan goi -
# khong chi cham, ma tren Windows con gay crash native (access violation
# 0xC0000005) khi load lai model nhieu lan xen ke voi goi Ollama trong
# cung 1 process (xac nhan thuc nghiem tren may nguoi dung). Cache 1
# instance duy nhat cho ca process, giong pattern _bm25_corpus_cache/
# _semantic_cache_holder da co san trong app/chain.py.
_embeddings_cache: dict = {"instance": None}
_vectorstore_cache: dict = {"instance": None}


def get_embeddings() -> HuggingFaceEmbeddings:
    """Embedding đa ngôn ngữ (Việt + Anh) qua BGE-m3, dùng chung cho ingest
    và truy vấn. Cache 1 instance duy nhất cho cả process - gọi
    reset_vectorstore_cache() nếu cần buộc tải lại (vd đổi model runtime,
    hoặc cô lập giữa các test)."""
    if _embeddings_cache["instance"] is None:
        _embeddings_cache["instance"] = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": resolve_device()},
        )
    return _embeddings_cache["instance"]

def get_vectorstore(embeddings=None) -> Chroma:
    """Chroma persist local tại settings.chroma_path. Khi KHÔNG truyền
    `embeddings` (trường hợp production thật), cache 1 instance Chroma duy
    nhất (dùng chung get_embeddings() đã cache) thay vì tạo mới mỗi lần
    gọi. Khi CÓ truyền `embeddings` tường minh (vd test dùng FakeEmbeddings),
    LUÔN tạo Chroma mới, không đụng cache — giữ test độc lập với nhau và
    độc lập với trạng thái cache production."""
    if embeddings is not None:
        return Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
            persist_directory=settings.chroma_path,
        )
    if _vectorstore_cache["instance"] is None:
        _vectorstore_cache["instance"] = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=get_embeddings(),
            persist_directory=settings.chroma_path,
        )
    return _vectorstore_cache["instance"]

def reset_vectorstore_cache() -> None:
    """Xoá cache embeddings + vectorstore - gọi khi cần buộc tải lại (đổi
    settings.embedding_model/chroma_path lúc runtime, hoặc cô lập giữa các
    test cần instance sạch)."""
    _embeddings_cache["instance"] = None
    _vectorstore_cache["instance"] = None
