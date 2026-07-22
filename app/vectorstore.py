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
